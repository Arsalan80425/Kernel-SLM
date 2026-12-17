import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 1D convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= batch_size * out_channels * (input_size - kernel_size + 2 * padding) / stride) {
        return;
    }

    int b = output_idx / (out_channels * (input_size - kernel_size + 2 * padding) / stride);
    int c_out = (output_idx / (input_size - kernel_size + 2 * padding) / stride) % out_channels;
    int t_out = output_idx % (input_size - kernel_size + 2 * padding) / stride;

    int c_in_start = c_out * in_channels / out_channels;
    int c_in_end = (c_out + 1) * in_channels / out_channels;

    float sum = 0.0f;
    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        int input_start = t_out * stride - padding;
        for (int k = 0; k < kernel_size; ++k) {
            int t_in = input_start + k * dilation;
            if (t_in >= 0 && t_in < input_size) {
                int input_idx = b * in_channels * input_size + c_in * input_size + t_in;
                int weight_idx = c_out * in_channels * kernel_size / groups + c_in * kernel_size + k;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[output_idx] = sum;
}

torch::Tensor conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_size = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int output_size = (input_size - kernel_size + 2 * padding) / stride;
    auto output = torch::empty({batch_size, out_channels, output_size}, input.options());

    int total_elements = batch_size * out_channels * output_size;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation, int groups);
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
        return conv1d_extension.conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.stride[0],
            self.conv1d.padding[0],
            self.conv1d.dilation[0],
            self.conv1d.groups
        )