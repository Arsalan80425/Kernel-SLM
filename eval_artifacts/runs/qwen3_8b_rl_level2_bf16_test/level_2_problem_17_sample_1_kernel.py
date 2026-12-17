import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + InstanceNorm2d + Division
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void conv_instance_norm_divide_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size,
    float eps,
    float divide_by
) {
    int idx = blockIdx.x;
    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int h_in_start = h_out * kernel_size;
    int w_in_start = w_out * kernel_size;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    float total_sum = block_reduce_sum(sum);
    float total_sum_sq = block_reduce_sum(sum_sq);

    float mean = total_sum / (kernel_size * kernel_size);
    float variance = (total_sum_sq / (kernel_size * kernel_size)) - (mean * mean);

    float inv_std = rsqrtf(variance + eps);

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];
                float normalized = (val - mean) * inv_std;
                normalized = normalized * weight[c] + bias[c];
                normalized /= divide_by;
                output[input_idx] = normalized;
            }
        }
    }
}

torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps, float divide_by) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_size = input.stride(2);
    int H_out = H_in / kernel_size;
    int W_out = W_in / kernel_size;

    auto output = torch::empty_like(input);
    int num_blocks = N * C * H_out * W_out;
    dim3 grid(num_blocks);
    dim3 block(256);

    conv_instance_norm_divide_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size,
        eps,
        divide_by
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps, float divide_by);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            x,
            self.instance_norm.weight,
            self.instance_norm.bias,
            self.instance_norm.eps,
            self.divide_by
        )