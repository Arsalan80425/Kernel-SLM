import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    int input_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int output_length,
    int batch_size,
    int output_channels,
    int input_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels) return;

    int b = idx / output_channels;
    int c = idx % output_channels;

    int start = b * input_channels + c;
    int end = start + input_channels * output_length;
    for (int i = start; i < end; i += blockDim.x * gridDim.x) {
        int input_c = i % input_channels;
        int input_idx = (i / input_channels) * input_channels + input_c;
        output[i] = input[input_idx];
    }
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int output_length
) {
    auto input_channels = input.size(1);
    auto batch_size = input.size(0);
    auto input_length = input.size(2);

    auto output = torch::empty({batch_size, output_length, input_channels}, input.options());

    int total_elements = batch_size * output_length * input_channels;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        output_length,
        batch_size,
        output.size(2),
        input_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int output_length);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0],
            self.conv1d_transpose.output_length
        )