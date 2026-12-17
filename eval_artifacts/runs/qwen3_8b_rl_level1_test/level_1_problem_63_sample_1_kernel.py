import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + Pooling
source = """
#include <torch/extension.h>
#include <cmath>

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

__global__ void fused_conv_pool_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out, int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window start coordinates
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;

    // Loop through kernel elements
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_start + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_start + kw;

            // Check if input window is valid
            if (h_in < 0 || h_in >= H_in || w_in < 0 || w_in >= W_in) {
                continue;
            }

            int input_idx = n * C_in * H_in * W_in + 
                          c_out * H_in * W_in + 
                          h_in * W_in + 
                          w_in;

            float input_val = input[input_idx];
            float weight_val = weight[(c_out * C_in / groups) * kernel_size * kernel_size + kh * kernel_size + kw];
            sum += input_val * weight_val;
        }
    }

    // Apply bias and pooling
    sum += bias[c_out];
    float output_val = sum / (kernel_size * kernel_size);
    output[idx] = output_val;
}

torch::Tensor fused_conv_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out, kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, groups: int = 1):
        super().__init__()
        self.conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, groups=groups
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_conv_pool_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias,
            self.conv.kernel_size[0], 
            self.conv.stride[0], 
            self.conv.padding[0], 
            self.conv.groups
        )