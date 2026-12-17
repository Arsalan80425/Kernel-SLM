import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + LayerNorm + GELU + scaling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.f);
    return v;
}

__global__ void conv_transpose_layer_norm_gelu_scale_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    float eps,
    float scaling_factor,
    int N, int C_in, int C_out, int D, int H, int W,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    int output_D, int output_H, int output_W
) {
    const int n = blockIdx.x;
    const int c_out = blockIdx.y;
    const int d_out = blockIdx.z;

    const int spatial_elements = D * H * W;
    const int total_elements = C_in * spatial_elements;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        const int input_offset = n * C_in * spatial_elements + c_in * spatial_elements;
        for (int d = 0; d < D; ++d) {
            const int d_start = d * stride_D - padding_D;
            for (int h = 0; h < H; ++h) {
                const int h_start = h * stride_H - padding_H;
                for (int w = 0; w < W; ++w) {
                    const int w_start = w * stride_W - padding_W;
                    const int d_out_idx = d_start + d_out;
                    const int h_out_idx = h_start + d_out;
                    const int w_out_idx = w_start + d_out;
                    if (d_out_idx >= 0 && d_out_idx < output_D && h_out_idx >= 0 && h_out_idx < output_H && w_out_idx >= 0 && w_out_idx < output_W) {
                        const int input_idx = input_offset + d * H * W + h * W + w;
                        sum += input[input_idx];
                        sum_sq += input[input_idx] * input[input_idx];
                    }
                }
            }
        }
    }

    const float mean = block_reduce_sum(sum) / total_elements;
    const float variance = (block_reduce_sum(sum_sq) / total_elements) - (mean * mean);

    __shared__ float mean_shared;
    __shared__ float rsqrt_var_shared;
    __shared__ float scale_shared;
    __shared__ float bias_shared;

    if (threadIdx.x == 0) {
        mean_shared = mean;
        rsqrt_var_shared = rsqrtf(variance + eps);
        scale_shared = (weight ? weight[c_out] : 1.0f) * rsqrt_var_shared;
        bias_shared = (bias ? bias[c_out] : 0.0f) * rsqrt_var_shared;
    }
    __syncthreads();

    const float scale = scale_shared;
    const float bias = bias_shared;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        const int input_offset = n * C_in * spatial_elements + c_in * spatial_elements;
        for (int d = 0; d < D; ++d) {
            const int d_start = d * stride_D - padding_D;
            for (int h = 0; h < H; ++h) {
                const int h_start = h * stride_H - padding_H;
                for (int w = 0; w < W; ++w) {
                    const int w_start = w * stride_W - padding_W;
                    const int d_out_idx = d_start + d_out;
                    const int h_out_idx = h_start + d_out;
                    const int w_out_idx = w_start + d_out;
                    if (d_out_idx >= 0 && d_out_idx < output_D && h_out_idx >= 0 && h_out_idx < output_H && w_out_idx >= 0 && w_out_idx < output_W) {
                        const int input_idx = input_offset + d * H * W + h * W + w;
                        const float val = (input[input_idx] - mean) * scale + bias;
                        const float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
                        output[input_idx] = gelu * scaling_factor;
                    }
                }
            }
        }
    }
}

torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W
) {
    const int N = input.size(0);
    const int C_in = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    const int output_D = (D - 1) * stride_D + kernel_D - 2 * padding_D;
    const int output_H = (H - 1) * stride_H + kernel_H - 2 * padding_H;
    const int output_W = (W - 1) * stride_W + kernel_W - 2 * padding_W;

    const int C_out = weight.size(0);
    auto output = torch::empty({N, C_out, output_D, output_H, output_W}, input.options());

    const dim3 grid(N, C_out, output_D);
    const dim3 block(256);

    conv_transpose_layer_norm_gelu_scale_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        eps,
        scaling_factor,
        N, C_in, C_out, D, H, W,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        output_D, output_H, output_W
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
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W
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
        
        return conv_ext.conv_transpose_layer_norm_gelu_scale_cuda(
            x,
            self.layer_norm.weight if self.layer_norm.elementwise_affine else torch.tensor([], device=x.device),
            self.layer_norm.bias if self.layer_norm.elementwise_affine else torch.tensor([], device=x.device),
            self.layer_norm.eps,
            self.scaling_factor,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2]
        )