import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Min + Sum + GELU + Add
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_min(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_min(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : INFINITY;
    val = warp_reduce_min(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose_min_sum_gelu_add_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int H_in, W_in,
    int C_out, int H_out, W_out,
    int kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
    int output_padding_h, output_padding_w
) {
    int idx = blockIdx.x;
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float min_val = INFINITY;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in_start * W_in + w_in_start;
        float val = input[input_idx];
        min_val = fminf(min_val, val);
    }

    min_val = block_reduce_min(min_val);

    float sum_val = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in_start * W_in + w_in_start;
        sum_val += input[input_idx];
    }

    sum_val = block_reduce_sum(sum_val) / C_in;

    float gelu = 0.5f * sum_val * (1.0f + tanhf(0.7978845608f * (sum_val + 0.044715f * sum_val * sum_val * sum_val)));

    int bias_idx = c_out;
    output[idx] = gelu + bias[bias_idx];
}

torch::Tensor conv_transpose_min_sum_gelu_add_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    dim3 grid(total_elements);
    dim3 block(256);

    conv_transpose_min_sum_gelu_add_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w, stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_min_sum_gelu_add_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_min_sum_gelu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_h, stride_w = self.conv_transpose.stride
        padding_h, padding_w = self.conv_transpose.padding
        output_padding_h, output_padding_w = self.conv_transpose.output_padding

        return conv_ext.conv_transpose_min_sum_gelu_add_cuda(
            x, self.conv_transpose.weight, self.bias,
            kernel_h, kernel_w, stride_h, stride_w,
            padding_h, padding_w, output_padding_h, output_padding_w
        )