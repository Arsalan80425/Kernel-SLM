import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input, const float* weight, float* output,
    int N, int C_in, int C_out, int L_in,
    int kernel_size, int stride, int padding, int output_padding,
    int groups, bool has_bias, const float* bias) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * (L_in - 1) * stride + 2 * padding + output_padding;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * ((L_in - 1) * stride + 2 * padding + output_padding));
    int c_out = (idx / ((L_in - 1) * stride + 2 * padding + output_padding)) % C_out;
    int l_out = idx % ((L_in - 1) * stride + 2 * padding + output_padding);
    
    // Calculate input indices
    int c_in = c_out / groups;
    int c_out_group = c_out % groups;
    int c_weight = c_out_group * C_in / groups;
    
    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int l_in_start = l_out - k * stride - padding;
        if (l_in_start < 0 || l_in_start >= L_in) continue;
        
        int input_idx = n * C_in * L_in + c_in * L_in + l_in_start;
        int weight_idx = c_weight * C_in * kernel_size + c_in * kernel_size + k;
        sum += input[input_idx] * weight[weight_idx];
    }
    
    if (has_bias) sum += bias[c_out_group];
    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride, int padding, int output_padding, int groups) {
    
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int kernel_size = weight.size(2);
    
    int L_out = (L_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    auto output = torch::empty({N, C_out, L_out}, input.options());
    
    int total_elements = N * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, C_out, L_in,
        kernel_size, stride, padding, output_padding,
        groups, bias.defined(), bias.const_data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    int stride, int padding, int output_padding, int groups);
"""

# Compile and load the CUDA extension
conv_transpose1d = load_inline(
    name='conv_transpose1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(
            x, self.conv1d_transpose.weight, self.conv1d_transpose.bias,
            self.conv1d_transpose.stride[0], self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0], self.conv1d_transpose.groups
        )