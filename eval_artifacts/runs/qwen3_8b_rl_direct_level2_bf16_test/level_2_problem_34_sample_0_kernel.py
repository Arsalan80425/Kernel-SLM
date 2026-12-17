import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, LayerNorm, GELU, and scaling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void conv_transpose_layer_norm_gelu_scale_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    float eps,
    float scaling_factor,
    int batch_size,
    int in_channels,
    int out_channels,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int n = blockIdx.x;
    if (n >= batch_size) return;

    int total_output_elements = D_out * H_out * W_out;
    int tid = threadIdx.x;
    int output_idx = n * out_channels * total_output_elements + tid;

    if (output_idx >= out_channels * total_output_elements) return;

    int c = output_idx / total_output_elements;
    int spatial_idx = output_idx % total_output_elements;
    int d = spatial_idx / (H_out * W_out);
    int h = (spatial_idx % (H_out * W_out)) / W_out;
    int w = spatial_idx % W_out;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d = d - kd + padding_d;
        if (input_d < 0 || input_d >= D_in) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = h - kh + padding_h;
            if (input_h < 0 || input_h >= H_in) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = w - kw + padding_w;
                if (input_w < 0 || input_w >= W_in) continue;

                int input_idx = n * in_channels * D_in * H_in * W_in +
                                c * D_in * H_in * W_in +
                                input_d * H_in * W_in +
                                input_h * W_in +
                                input_w;

                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
                sum_val += val;
            }
        }
    }

    float mean = sum_val / kernel_d / kernel_h / kernel_w;
    float var = (block_reduce_sum((tid < kernel_d * kernel_h * kernel_w) ? (input[tid] - mean) * (input[tid] - mean) : 0.0f) / (kernel_d * kernel_h * kernel_w)) + eps;
    float inv_std = rsqrtf(var);

    float normalized = (max_val - mean) * inv_std;
    float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
    output[output_idx] = gelu * scaling_factor;
}

torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    auto input_contig = input.contiguous();
    auto output = torch::empty_like(input_contig);

    int batch_size = input_contig.size(0);
    int in_channels = input_contig.size(1);
    int out_channels = weight.size(0);
    int D_in = input_contig.size(2);
    int H_in = input_contig.size(3);
    int W_in = input_contig.size(4);
    int D_out = (D_in + 2 * padding_d - kernel_d) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    int total_output_elements = D_out * H_out * W_out;
    int num_blocks = batch_size * out_channels;
    int threads_per_block = 256;

    conv_transpose_layer_norm_gelu_scale_kernel<<<num_blocks, threads_per_block>>>(
        input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        eps,
        scaling_factor,
        batch_size,
        in_channels,
        out_channels,
        D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_layer_norm_gelu_scale_cuda'],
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
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        eps = self.layer_norm.eps
        scaling_factor = self.scaling_factor

        return conv_ext.conv_transpose_layer_norm_gelu_scale_cuda(
            x,
            weight,
            bias,
            eps,
            scaling_factor,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2]
        )