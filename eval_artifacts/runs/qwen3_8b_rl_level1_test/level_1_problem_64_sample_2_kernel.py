import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int batch_size,
    int input_length,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    // Calculate output indices
    int n = idx / (out_channels * output_length);
    int remainder = idx % (out_channels * output_length);
    int c_out = remainder / output_length;
    int l_out = remainder % output_length;

    // Calculate input channel and group
    int c_in = c_out * in_channels / out_channels;
    int g = c_out / in_channels;

    // Calculate input start position
    int l_in_start = (l_out - output_padding - kernel_size) / stride;
    if (l_in_start < -padding) l_in_start = 0;

    float val = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int l_in = l_in_start + k;
        if (l_in >= 0 && l_in < input_length) {
            val += input[g * in_channels * input_length + c_in + l_in * in_channels];
        }
    }
    output[idx] = val;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int in_channels = input.size(1);
    int out_channels = in_channels * groups;
    int input_length = input.size(2);
    int output_length = (input_length - 1) * stride + kernel_size - 2 * padding + output_padding + 1;

    torch::Tensor output = torch::empty({input.size(0), out_channels, output_length}, input.options());
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        input.size(0),
        input_length,
        output_length
    );
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups);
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
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0],
            self.conv1d_transpose.groups
        )