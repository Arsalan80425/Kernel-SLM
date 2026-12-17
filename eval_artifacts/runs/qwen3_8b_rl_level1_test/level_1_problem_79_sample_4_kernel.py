import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int kernel_size, int stride, int padding, int dilation,
    int input_length, int output_length) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    int b = idx / (out_channels * output_length);
    int rem = idx % (out_channels * output_length);
    int c_out = rem / output_length;
    int l_out = rem % output_length;

    int c_in = c_out / weight_dim;
    int k = c_out % weight_dim;

    int start = l_out * stride - dilation * (k - 1) - padding;
    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int l_in = start + i * dilation;
        if (l_in >= 0 && l_in < input_length) {
            int input_idx = b * in_channels * input_length + c_in * input_length + l_in;
            sum += input[input_idx] * weight[k * kernel_size + i];
        }
    }

    int output_idx = b * out_channels * output_length + c_out * output_length + l_out;
    output[output_idx] = sum + (bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride, int padding, int dilation) {

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);

    int kernel_size = weight.size(0);
    int out_channels = weight.size(1);
    int output_length = (input_length - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>() if bias.defined() else nullptr,
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        kernel_size, stride, padding, dilation,
        input_length, output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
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
        weight = self.conv1d_transpose.weight
        bias = self.conv1d_transpose.bias
        return conv_transpose1d.conv_transpose1d_cuda(
            x, weight, bias, self.conv1d_transpose.stride[0], self.conv1d_transpose.padding[0], self.conv1d_transpose.dilation[0]
        )