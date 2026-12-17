import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;

    int c_in = c_out * in_channels / out_channels;
    int c_in_group = c_in % groups;
    int c_out_group = c_out % groups;

    int input_length = (output_length - kernel_size) / stride + 1;
    int input_start = c_in_group * input_length;
    int input_end = input_start + input_length;

    int output_length = (input_length - 1) * stride + kernel_size + output_padding;

    int output_start = c_out_group * output_length;
    int output_end = output_start + output_length;

    for (int i = input_start; i < input_end; ++i) {
        int output_idx = b * out_channels * output_length + c_out_group * output_length + i * stride + c_in_group;
        output[output_idx] = input[b * in_channels * input_length + c_in_group * input_length + i];
    }
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);

    int output_length = (input_length - 1) * stride + kernel_size + output_padding;
    int out_channels = in_channels * groups;

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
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