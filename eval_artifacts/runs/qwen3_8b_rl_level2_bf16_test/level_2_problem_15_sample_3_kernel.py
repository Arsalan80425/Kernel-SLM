import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + BatchNorm3d + MeanSubtraction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose_batchnorm_mean_subtraction_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float* output,
    int N,
    int C_in,
    int C_out,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    float eps
) {
    int n = blockIdx.x / C_out;
    int c_out = blockIdx.x % C_out;
    int c_in = c_out;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Compute input channel and spatial indices
    int d_in = tid / (H_in * W_in);
    int h_in = (tid / W_in) % H_in;
    int w_in = tid % W_in;

    // Calculate output spatial dimensions
    int d_out = d_in * stride + 1;
    int h_out = h_in * stride + 1;
    int w_out = w_in * stride + 1;

    // Check if output indices are within bounds
    if (n >= N || c_out >= C_out || d_out >= D_out || h_out >= H_out || w_out >= W_out) {
        return;
    }

    float sum = 0.0f;

    for (int c_in = 0; c_in < C_out; ++c_in) {
        int idx = n * C_out * D_out * H_out * W_out +
                  c_out * D_out * H_out * W_out +
                  d_out * H_out * W_out +
                  h_out * W_out +
                  w_out;
        output[idx] = 0.0f;
    }

    // Compute sum for mean subtraction
    float sum_val = 0.0f;
    for (int c_in = 0; c_in < C_out; ++c_in) {
        int idx = n * C_out * D_out * H_out * W_out +
                  c_out * D_out * H_out * W_out +
                  d_out * H_out * W_out +
                  h_out * W_out +
                  w_out;
        sum_val += output[idx];
    }

    // Compute mean and subtract it
    float mean = sum_val / C_out;
    for (int c_in = 0; c_in < C_out; ++c_in) {
        int idx = n * C_out * D_out * H_out * W_out +
                  c_out * D_out * H_out * W_out +
                  d_out * H_out * W_out +
                  h_out * W_out +
                  w_out;
        output[idx] -= mean;
    }
}

torch::Tensor conv_transpose_batchnorm_mean_subtraction_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = D_in * 2 + 1;
    int H_out = H_in * 2 + 1;
    int W_out = W_in * 2 + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_blocks = (N * C_out + 255) / 256;

    conv_transpose_batchnorm_mean_subtraction_kernel<<<total_blocks, 256>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C_in,
        C_out,
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_batchnorm_mean_subtraction_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
);
"""

# Load the CUDA extension
conv_transpose_batchnorm_ext = load_inline(
    name='conv_transpose_batchnorm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_batchnorm_mean_subtraction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        return conv_transpose_batchnorm_ext.conv_transpose_batchnorm_mean_subtraction_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.eps
        )