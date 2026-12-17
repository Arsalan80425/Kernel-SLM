import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void convtranspose1d_kernel(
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
    int total_elements = batch_size * out_channels * output_length;
    if (idx >= total_elements) return;

    // Calculate (n, c, l)
    int n = idx / (out_channels * output_length);
    int remaining = idx % (out_channels * output_length);
    int c = remaining / output_length;
    int l = remaining % output_length;

    // Calculate input position
    int input_start = l * stride - padding;
    int valid_input_start = input_start >= 0 ? input_start : 0;
    int valid_input_end = (l + kernel_size) * stride - padding;
    int valid_input_length = valid_input_start < input_length ? valid_input_end : input_length;

    // Compute output
    float sum = 0.0f;
    for (int k = valid_input_start; k < valid_input_length; ++k) {
        int input_c = c * groups + (k - valid_input_start) / stride;
        if (input_c >= in_channels) continue;
        sum += input[n * in_channels * input_length + input_c * input_length + k];
    }
    output[idx] = sum;
}

torch::Tensor convtranspose1d_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int batch_size = input.size(0);
    int input_length = input.size(2);
    int output_length = (input_length + 2 * padding - output_padding) / stride + output_padding;

    torch::Tensor output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    convtranspose1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        batch_size,
        input_length,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor convtranspose1d_cuda(torch::Tensor input, int in_channels, int out_channels, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
convtranspose1d_extension = load_inline(
    name='convtranspose1d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['convtranspose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return convtranspose1d_extension.convtranspose1d_cuda(
            x,
            self.conv1d_transpose.in_channels,
            self.conv1d_transpose.out_channels,
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0],
            self.conv1d_transpose.groups
        )