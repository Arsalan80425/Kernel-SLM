import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, and Mish activation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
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

__global__ void conv_sub_mish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels,
    int out_channels, int H_in, int W_in, int H_out, int W_out,
    int kernel_h, int kernel_w, float sub1, float sub2,
    float alpha, float beta
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    int n = idx / (out_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % out_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in_start = h_out * 2 + kh;
        if (h_in_start < 0 || h_in_start >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in_start = w_out * 2 + kw;
            if (w_in_start < 0 || w_in_start >= W_in) continue;
            int c_in = c_out;
            sum += input[(n * in_channels + c_in) * H_in * W_in + h_in_start * W_in + w_in_start];
        }
    }

    sum = block_reduce_sum(sum);
    float max_val = block_reduce_max(sum);
    float sum_sq = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in_start = h_out * 2 + kh;
        if (h_in_start < 0 || h_in_start >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in_start = w_out * 2 + kw;
            if (w_in_start < 0 || w_in_start >= W_in) continue;
            int c_in = c_out;
            sum_sq += input[(n * in_channels + c_in) * H_in * W_in + h_in_start * W_in + w_in_start];
        }
    }

    sum_sq = block_reduce_sum(sum_sq);
    float variance = (sum_sq / kernel_h / kernel_w) - (max_val * max_val);
    float std_dev = sqrtf(variance);

    float x = (sum - max_val) / std_dev;
    x = x * tanhf(alpha * (x + beta));
    x = x - sub1 - sub2;

    output[idx] = x;
}

torch::Tensor conv_sub_mish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, float sub1, float sub2,
    float alpha, float beta
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int out_channels = weight.size(0);
    int H_out = H_in - kernel_h + 1;
    int W_out = W_in - kernel_w + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = batch_size * out_channels * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_sub_mish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        H_in,
        W_in,
        H_out,
        W_out,
        kernel_h,
        kernel_w,
        sub1,
        sub2,
        alpha,
        beta
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_sub_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, float sub1, float sub2, float alpha, float beta);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_sub_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        return conv_ext.conv_sub_mish_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.kernel_size[1],
            self.subtract_value_1, self.subtract_value_2,
            self.conv.alpha, self.conv.beta
        )