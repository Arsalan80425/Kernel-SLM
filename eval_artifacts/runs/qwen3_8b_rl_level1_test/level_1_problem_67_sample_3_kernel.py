import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Conv1d
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, const float* bias, float* output,
                              int batch_size, int in_channels, int out_channels, int kernel_size,
                              int stride, int padding, int length, int length_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * length_out) return;

    int n = idx / (out_channels * length_out);
    int remaining = idx % (out_channels * length_out);
    int c_out = remaining / length_out;
    int l_out = remaining % length_out;

    int start_l = l_out * stride - padding;
    float sum = 0.0f;

    for (int c_in = c_out * in_channels / out_channels; c_in < (c_out + 1) * in_channels / out_channels; ++c_in) {
        for (int k = 0; k < kernel_size; ++k) {
            int l_in = start_l + k;
            if (l_in >= 0 && l_in < length) {
                int input_idx = n * in_channels * length + c_in * length + l_in;
                int weight_idx = c_out * in_channels / out_channels * kernel_size + c_in - (c_out * in_channels / out_channels) + k;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }
    output[idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int length = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(1);

    int length_out = (length + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, length_out}, input.options());
    int num_elements = batch_size * out_channels * length_out;

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        length,
        length_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv1d.weight
        bias = self.conv1d.bias
        return conv1d_extension.conv1d_cuda(x, weight, bias, self.conv1d.stride[0], self.conv1d.padding[0])