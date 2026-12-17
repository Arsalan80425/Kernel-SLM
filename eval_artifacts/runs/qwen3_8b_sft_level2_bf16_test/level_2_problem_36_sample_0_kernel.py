```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose, min, sum, GELU, and bias addition
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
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
    for (int mask = 16; mask > 0; mask /= 2) {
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

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output, int B, int C, int H, int W, int C_out, int H_out, int W_out, int kernel_size, int stride, int padding, int output_padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H_out * W_out) return;

    int b = idx / (H_out * W_out);
    int remainder = idx % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float min_val = INFINITY;

    for (int c = 0; c < C_out; ++c) {
        int end_h = start_h + kernel_size * stride;
        int end_w = start_w + kernel_size * stride;

        float sum_val = 0.0f;

        for (int h_in = start_h; h_in < end_h; h_in += stride) {
            for (int w_in = start_w; w_in < end_w; w_in += stride) {
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    sum_val += input[b * C * H * W + c * H * W + h_in * W + w_in];
                }
            }
        }

        min_val = fminf(min_val, sum_val);
    }

    float gelu_val = 0.5f * min_val * (1.0f + tanhf(0.7978845608f * (min_val + 0.044715f * min_val * min_val * min_val)));

    int bias_idx = b * H_out * W_out;
    output[idx] = gelu_val + bias[bias_idx];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int C_out = C * kernel_size * kernel_size;
    int H_out = (H + 2 * padding - output_padding) / stride + output_padding;
    int W_out = (W + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({B, 1, H_out, W_out}, input.options());

    int num_elements = B * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W, C_out, H_out, W_out,
        kernel_size, stride, padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv