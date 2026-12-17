import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA kernel for ConvTranspose1d with accurate output length calculation and group handling
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                        int N, int C_in, int C_out, int L_in, int L_out, 
                                        int kernel_size, int stride, int padding, int output_padding, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * L_out) return;

    int n = idx / (C_out * L_out);
    int remainder = idx % (C_out * L_out);
    int c_out = remainder / L_out;
    int l_out = remainder % L_out;

    // Calculate input channel index based on groups
    int group = c_out / (C_out / groups);
    int c_in = (c_out % (C_out / groups)) * (C_in / groups);

    int start_l_in = (l_out - output_padding) * stride - padding;
    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int l_in = start_l_in + i;
        if (l_in >= 0 && l_in < L_in) {
            int input_idx = n * C_in * L_in + c_in * L_in + l_in;
            sum += input[input_idx] * weight[group * (C_in / groups) * kernel_size + (c_in % (C_in / groups)) * kernel_size + i];
        }
    }

    if (bias) {
        sum += bias[group * (C_out / groups) + c_out % (C_out / groups)];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    int kernel_size, int stride, int padding, int output_padding, int groups) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int L_out = (L_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({N, C_out, L_out}, input.options());

    int num_elements = N * C_out * L_out;
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, C_out, L_in, L_out,
        kernel_size, stride, padding, output_padding, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Load the corrected CUDA extension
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
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.empty(0),
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0],
            self.conv1d_transpose.groups
        )