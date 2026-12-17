import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for Conv1d
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void conv1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool use_bias,
    const float* bias,
    int batch_size,
    int input_length,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_length;
    if (idx >= total_elements) return;

    // Decompose index into batch, channel, output_pos
    int batch = idx / (out_channels * output_length);
    int rem = idx % (out_channels * output_length);
    int channel = rem / output_length;
    int output_pos = rem % output_length;

    // Calculate input start and end positions
    int input_start = output_pos * stride - padding;
    int input_end = input_start + kernel_size;
    int sum = 0.0f;

    // Apply weight and accumulate
    for (int i = 0; i < kernel_size; ++i) {
        int input_idx = input_start + i * dilation;
        if (input_idx >= 0 && input_idx < input_length) {
            sum += weight[channel * kernel_size + i] * input[batch * in_channels * input_length + channel * input_length + input_idx];
        }
    }

    // Apply bias if needed
    if (use_bias) {
        sum += bias[channel];
    }

    output[idx] = sum;
}

torch::Tensor conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    bool use_bias,
    torch::Tensor bias
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(1);
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        use_bias,
        bias.const_data_ptr<float>() if use_bias else nullptr,
        batch_size,
        input_length,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation, bool use_bias, torch::Tensor bias);
"""

# Load the CUDA extension
conv1d_cuda = load_inline(
    name='conv1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_cuda.conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.stride[0],
            self.conv1d.padding[0],
            self.conv1d.dilation[0],
            self.conv1d.bias is not None,
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0)
        )