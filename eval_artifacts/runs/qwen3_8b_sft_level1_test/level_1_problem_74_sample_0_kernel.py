import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int input_length,
    int output_length,
    int num_elements,
    int kernel_size_total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Compute output indices
    int n = idx / (out_channels * output_length);
    int remainder = idx % (out_channels * output_length);
    int c_out = remainder / output_length;
    int l_out = remainder % output_length;

    // Compute input indices
    int c_in = c_out;
    int l_in_start = (l_out - padding) / stride;
    float sum = 0.0f;

    // Iterate over kernel positions
    for (int k = 0; k < kernel_size; ++k) {
        int l_in = l_in_start + k * dilation;
        if (l_in >= 0 && l_in < input_length) {
            sum += input[c_in * input_length + l_in];
        }
    }

    // Apply weight and bias
    sum *= weight[c_out * in_channels + c_in];
    if (bias) sum += bias[c_out];

    output[n * out_channels * output_length + c_out * output_length + l_out] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int input_length = input.size(2);
    int output_length = (input_length - padding) / stride + 1;

    auto output = torch::empty({input.size(0), out_channels, output_length}, input.options());

    int num_elements = output.numel();
    int kernel_size_total = kernel_size;

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        input_length,
        output_length,
        num_elements,
        kernel_size_total
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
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
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.tensor([]),
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )