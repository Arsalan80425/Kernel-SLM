import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose1d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int M, int C_in, int L_out,
    int C_out, int K, int S, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * L_out) return;

    // Calculate output indices
    int m = idx / (C_out * L_out);
    int remainder = idx % (C_out * L_out);
    int c_out = remainder / L_out;
    int l_out = remainder % L_out;

    // Calculate input indices
    int start = l_out * S - (K - 1) * D;
    int end = l_out * S + 1;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int k = start; k < end; ++k) {
            if (k >= 0 && k < L_out * S) {
                int c_in_idx = c_in * K * S * D + c_out * K * D + k * D + (k - start) * S;
                sum += input[m * C_in * L_out * S * D + c_in_idx];
            }
        }
    }

    // Apply weight and add bias if needed
    int weight_idx = c_out * C_in * K * S * D + c_in * K * S * D + (start - l_out * S) * S * D + (k - start) * S;
    sum += weight[weight_idx] * sum;

    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input, 
    torch::Tensor weight,
    int stride,
    int dilation
) {
    int M = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int L_out = (L_in - 1) * stride + (weight.size(2) - 1) * dilation + 1;

    auto output = torch::empty({M, weight.size(0), L_out}, input.options());
    int total_elements = M * weight.size(0) * L_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, C_in, L_out,
        weight.size(0), weight.size(2), stride, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int dilation);
"""

# Compile and load the CUDA extension
conv_cuda = load_inline(
    name='conv_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_cuda.conv_transpose1d_cuda(x, self.conv1d.weight, self.conv1d.stride[0], self.conv1d.dilation[0])