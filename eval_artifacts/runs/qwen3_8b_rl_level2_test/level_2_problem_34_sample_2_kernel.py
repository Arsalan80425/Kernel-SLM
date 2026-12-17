import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + LayerNorm + GELU + scaling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    return warp_reduce_sum(v);
}

__global__ void conv_transpose_layer_norm_gelu_scale_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    float eps,
    float scaling_factor,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int output_batch,
    int output_channels,
    int output_depth,
    int output_height,
    int output_width,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_elements = output_batch * output_channels * output_depth * output_height * output_width;
    if (idx >= num_elements) return;

    int b = idx / (output_channels * output_depth * output_height * output_width);
    int rem = idx % (output_channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem = rem % (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem = rem % (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_out * stride_d - padding_d - kd;
        if (d_in < 0 || d_in >= input_depth) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_out * stride_h - padding_h - kh;
            if (h_in < 0 || h_in >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_out * stride_w - padding_w - kw;
                if (w_in < 0 || w_in >= input_width) continue;

                int input_idx = ((b * input_channels + c) * input_depth + d_in) * input_height * input_width + h_in * input_width + w_in;
                float val = input[input_idx];

                sum += val;
                sum_sq += val * val;
            }
        }
    }

    float mean = sum / kernel_d / kernel_h / kernel_w;
    float var = (sum_sq / kernel_d / kernel_h / kernel_w) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    sum = 0.0f;
    sum_sq = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_out * stride_d - padding_d - kd;
        if (d_in < 0 || d_in >= input_depth) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_out * stride_h - padding_h - kh;
            if (h_in < 0 || h_in >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_out * stride_w - padding_w - kw;
                if (w_in < 0 || w_in >= input_width) continue;

                int input_idx = ((b * input_channels + c) * input_depth + d_in) * input_height * input_width + h_in * input_width + w_in;
                float val = input[input_idx];

                float normalized = (val - mean) * inv_std;
                normalized = 0.5f * (1.0f + erff(normalized));
                normalized = normalized * weight[c] + bias[c];

                sum += normalized;
                sum_sq += normalized * normalized;
            }
        }
    }

    float mean2 = sum / kernel_d / kernel_h / kernel_w;
    float var2 = (sum_sq / kernel_d / kernel_h / kernel_w) - (mean2 * mean2);
    float inv_std2 = rsqrtf(var2 + eps);

    float final_val = block_reduce_sum(sum) * inv_std2;
    final_val = final_val * scaling_factor;

    int output_idx = ((b * output_channels + c) * output_depth + d_out) * output_height * output_width + h_out * output_width + w_out;
    output[output_idx] = final_val;
}

torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w
) {
    auto input_sizes = input.sizes();
    auto output_sizes = input_sizes;
    output_sizes[1] = weight.size(0);
    output_sizes[2] = output_sizes[2] * stride_d - 2 * padding_d;
    output_sizes[3] = output_sizes[3] * stride_h - 2 * padding_h;
    output_sizes[4] = output_sizes[4] * stride_w - 2 * padding_w;

    auto output = torch::empty(output_sizes, input.options());
    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose_layer_norm_gelu_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        eps,
        scaling_factor,
        input_sizes[0],
        input_sizes[1],
        input_sizes[2],
        input_sizes[3],
        input_sizes[4],
        output_sizes[0],
        output_sizes[1],
        output_sizes[2],
        output_sizes[3],
        output_sizes[4],
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        return fused_ops.fused_op_cuda(
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.layer_norm.eps,
            self.scaling_factor,
            kernel_size[0],
            kernel_size[1],
            kernel_size[2],
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2]
        )