import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_length,
    int output_length,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    // Calculate output indices
    int n = idx / (out_channels * output_length);
    int remaining = idx % (out_channels * output_length);
    int c_out = remaining / output_length;
    int l_out = remaining % output_length;

    // Calculate input indices
    int c_in = c_out % in_channels;
    int kernel_start = c_out / in_channels;
    int input_start = (l_out - kernel_start * stride) / dilation - padding;

    if (input_start < 0 || input_start >= input_length) {
        output[idx] = 0.0f;
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int input_l = input_start + k * dilation;
        if (input_l >= 0 && input_l < input_length) {
            sum += input[n * in_channels * input_length + c_in * input_length + input_l];
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int out_channels
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);

    int output_length = (input_length - 1) * stride + kernel_size - 2 * padding + dilation * (kernel_size - 1) + 1;
    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_length,
        output_length,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int out_channels);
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
            self.conv1d_transpose.out_channels
        )