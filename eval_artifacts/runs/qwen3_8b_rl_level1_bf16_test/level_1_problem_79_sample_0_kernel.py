import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_length,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output = batch_size * out_channels * output_length;
    if (output_idx >= total_output) return;

    int batch = output_idx / (out_channels * output_length);
    int remaining = output_idx % (out_channels * output_length);
    int channel = remaining / output_length;
    int output_time = remaining % output_length;

    float sum = 0.0f;

    for (int input_time = 0; input_time < kernel_size; ++input_time) {
        int start_input_time = output_time - (input_time * dilation) - padding;
        if (start_input_time < 0 || start_input_time >= input_length) continue;

        int input_channel = channel;
        int weight_idx = channel * in_channels * kernel_size + input_time;
        float val = input[input_idx] * weight[weight_idx];

        sum += val;
    }

    sum += bias[channel];
    output[output_idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_output = batch_size * out_channels * output_length;
    const int block_size = 256;
    int grid_size = (total_output + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_length,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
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
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv1d_transpose.weight
        bias = self.conv1d_transpose.bias
        stride = self.conv1d_transpose.stride[0]
        padding = self.conv1d_transpose.padding[0]
        dilation = self.conv1d_transpose.dilation[0]
        return conv_transpose1d.conv_transpose1d_cuda(x, weight, bias, stride, padding, dilation)