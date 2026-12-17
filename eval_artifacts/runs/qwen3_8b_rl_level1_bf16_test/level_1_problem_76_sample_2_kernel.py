import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 1D convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, const float* bias, float* output, 
                              int N, int C_in, int C_out, int L_in, int L_out, 
                              int kernel_size, int stride, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * L_out) return;

    // Calculate output indices
    int n = idx / (C_out * L_out);
    int c_out = (idx / L_out) % C_out;
    int l_out = idx % L_out;

    // Calculate input indices
    int start_l = l_out * stride - (kernel_size - 1) * dilation / 2;
    int input_start = n * C_in * L_in + c_in * L_in * kernel_size * kernel_size;
    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int input_start_i = input_start + (start_l + i * dilation) * C_in;
        for (int j = 0; j < kernel_size; ++j) {
            int input_idx = input_start_i + j;
            if (input_idx < N * C_in * L_in) {
                sum += weight[i * kernel_size + j] * input[input_idx];
            }
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[c_out];
    }

    output[idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                          int kernel_size, int stride, int dilation) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int L_out = (L_in - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({N, C_out, L_out}, input.options());

    int total_elements = N * C_out * L_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        output.mutable_data_ptr<float>(),
        N, C_in, C_out, L_in, L_out, 
        kernel_size, stride, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                          int kernel_size, int stride, int dilation);
"""

# Load the CUDA extension
conv1d_extension = load_inline(
    name='conv1d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_extension.conv1d_cuda(
            x, 
            self.conv1d.weight, 
            self.conv1d.bias if self.conv1d.bias is not None else torch.tensor([]), 
            self.conv1d.kernel_size[0], 
            self.conv1d.stride[0], 
            self.conv1d.dilation[0]
        )