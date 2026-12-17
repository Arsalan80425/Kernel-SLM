import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 1D convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, const float* bias, float* output,
                              int batch_size, int in_channels, int out_channels, int kernel_size,
                              int stride, int padding, int dilation, int groups) {
    int output_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_index >= batch_size * out_channels * output_length) return;

    int n = output_index / (out_channels * output_length);
    int c_out = (output_index / output_length) % out_channels;
    int l_out = output_index % output_length;

    int c_in_group = c_out % groups;
    int g = c_out / groups;

    int input_start = (n * in_channels + c_in_group) * input_length;
    float sum = 0.0f;

    for (int k = 0; k < kernel_size; ++k) {
        int l_in = l_out * stride - k * dilation + padding;
        if (l_in >= 0 && l_in < input_length) {
            sum += input[input_start + l_in];
        }
    }

    sum *= weight[g * in_channels * kernel_size + c_in_group * kernel_size + k];
    sum += bias[g * out_channels + c_out];
    output[output_index] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int dilation, int groups) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels, kernel_size,
        stride, padding, dilation, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int dilation, int groups);
"""

# Load the CUDA extension
conv1d_extension = load_inline(
    name='conv1d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv1d.weight
        bias = self.conv1d.bias
        return conv1d_extension.conv1d_cuda(x, weight, bias, self.conv1d.stride[0], self.conv1d.padding[0], self.conv1d.dilation[0], self.conv1d.groups)