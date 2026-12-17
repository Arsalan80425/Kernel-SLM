import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_length,
    int output_length,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    // Compute output dimensions
    int b = idx / (out_channels * output_length);
    int remainder = idx % (out_channels * output_length);
    int c_out = remainder / output_length;
    int l_out = remainder % output_length;

    // Compute input channel
    int c_in = c_out * in_channels / out_channels;
    int c_weight = c_out % (in_channels / groups) * groups + c_in % (in_channels / groups);

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int l_in = (l_out - k) * stride - padding;
        if (l_in >= 0 && l_in < input_length) {
            int input_idx = b * in_channels * input_length + c_in * input_length + l_in;
            int weight_idx = c_weight * (in_channels / groups) * kernel_size + k;
            sum += input[input_idx] * weight[weight_idx];
        }
    }

    int output_idx = b * out_channels * output_length + c_out * output_length + l_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int groups = in_channels / out_channels;
    int output_length = ((input_length - 1) * stride + kernel_size - 2 * padding + output_padding) / 1 + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int num_elements = batch_size * out_channels * output_length;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_length,
        output_length,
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
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_transpose_extension = load_inline(
    name='conv_transpose_extension',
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
        return conv_transpose_extension.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0]
        )