import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * (input->size(2) + 2 * padding - kernel_size + output_padding) / stride;
    if (index >= total_elements) return;

    // Calculate output dimensions
    int output_length = (input->size(2) + 2 * padding - kernel_size + output_padding) / stride + 1;
    int output_stride = output_length * in_channels;

    // Calculate output indices
    int n = index / (out_channels * output_stride);
    int c_out = (index / output_stride) % out_channels;
    int l_out = index % output_stride;

    // Calculate input indices
    int c_in = c_out * in_channels / out_channels;
    int l_in_start = l_out * stride - padding;
    int l_in_end = l_in_start + kernel_size;

    // Apply padding
    l_in_start = max(0, l_in_start);
    l_in_end = min(input->size(2), l_in_end);

    // Compute sum
    float sum = 0.0f;
    for (int l_in = l_in_start; l_in < l_in_end; ++l_in) {
        int input_idx = n * in_channels * input->size(2) + c_in * input->size(2) + l_in;
        sum += input[input_idx] * weight[c_out * in_channels * kernel_size + c_in * kernel_size + (l_in - l_in_start)];
    }

    // Apply bias
    if (bias) {
        sum += bias[c_out];
    }

    // Write output
    int output_idx = n * out_channels * output_length + c_out * output_length + l_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int output_length = (input_length + 2 * padding - kernel_size + output_padding) / stride + 1;
    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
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
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.tensor([]),
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0],
            self.conv1d_transpose.groups
        )