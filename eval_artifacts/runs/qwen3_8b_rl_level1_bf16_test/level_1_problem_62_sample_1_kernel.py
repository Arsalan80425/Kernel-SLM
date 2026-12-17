import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose2d CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose2d_kernel(
    const float* input, const float* weight, float* output,
    int M, int C, int H, int W,
    int K, int S, int P, int D,
    int C_out, int H_out, int W_out,
    int groups, bool bias_flag, const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int m = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window indices
    int h_in_start = h_out * S - P;
    int w_in_start = w_out * S - P;
    int h_in_end = h_in_start + K * D;
    int w_in_end = w_in_start + K * D;

    // Check window boundaries
    if (h_in_start < 0 || w_in_start < 0 || h_in_end > H || w_in_end > W) return;

    // Calculate output channel offset
    int c_in_start = c_out * C / C_out;
    int c_in_end = c_in_start + C / C_out;

    float sum = 0.0f;

    // Loop over kernel window
    for (int kh = 0; kh < K; ++kh) {
        int h_in = h_in_start + kh * D;
        for (int kw = 0; kw < K; ++kw) {
            int w_in = w_in_start + kw * D;

            // Check if input window is valid
            if (h_in < 0 || h_in >= H || w_in < 0 || w_in >= W) continue;

            // Calculate input channel index
            int c_in = c_in_start + (h_in - h_in_start) * K + (w_in - w_in_start);
            if (c_in < 0 || c_in >= C) continue;

            // Calculate weight index
            int weight_idx = (c_in / groups) * (C_out * K * K) + (c_out % groups) * (K * K) + kh * K + kw;
            float w_val = (bias_flag) ? (bias[c_out % groups] + weight[weight_idx]) : weight[weight_idx];

            sum += input[m * C * H * W + c_in * H * W + h_in * W + w_in] * w_val;
        }
    }

    // Warp reduction
    sum = warp_reduce_sum(sum);

    // Write final result if in the first warp of block
    if (threadIdx.x % WARP_SIZE == 0) {
        int output_idx = idx + (threadIdx.x / WARP_SIZE) * (M * C_out * H_out * W_out);
        output[output_idx] = sum;
    }
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation
) {
    int M = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int K = kernel_size;
    int S = stride;
    int P = padding;
    int D = dilation;

    int C_out = weight.size(0);
    int H_out = (H + 2 * P - D * (K - 1) - 1) / S + 1;
    int W_out = (W + 2 * P - D * (K - 1) - 1) / S + 1;

    torch::Tensor output = torch::empty({M, C_out, H_out, W_out}, input.options());

    int total_elements = M * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        M, C, H, W,
        K, S, P, D,
        C_out, H_out, W_out,
        input.size(1) / C_out, // groups
        bias.defined(), // bias_flag
        bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation
);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x, 
            self.conv2d.weight, 
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0), 
            self.conv2d.kernel_size[0], 
            self.conv2d.stride[0], 
            self.conv2d.padding[0], 
            self.conv2d.dilation[0]
        )