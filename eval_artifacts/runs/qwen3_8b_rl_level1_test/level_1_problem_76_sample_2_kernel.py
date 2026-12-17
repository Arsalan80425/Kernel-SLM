import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Conv1d
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int dilation,
    int input_length,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    // Calculate output dimensions
    int batch = idx / (out_channels * output_length);
    int rem = idx % (out_channels * output_length);
    int channel_out = rem / output_length;
    int output_pos = rem % output_length;

    // Calculate input start and end indices
    int input_start = output_pos * stride - (kernel_size - 1) * dilation;
    int input_end = input_start + kernel_size * dilation;

    float sum = 0.0f;
    for (int i = input_start; i < input_end; i += dilation) {
        int input_idx = batch * in_channels * input_length + channel_out * input_length + i;
        int weight_idx = channel_out * in_channels * kernel_size + (i - input_start) / dilation;
        sum += input[input_idx] * weight[weight_idx];
    }

    output[idx] = sum;
}

torch::Tensor conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int output_length = (input_length + stride - dilation) / stride;

    auto output = torch::empty({batch_size, weight.size(0), output_length}, input.options());

    int total_elements = batch_size * weight.size(0) * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        weight.size(0),
        weight.size(2),
        stride,
        dilation,
        input_length,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int dilation);
"""

# Compile and load the CUDA extension
conv1d_cuda = load_inline(
    name='conv1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_cuda.conv1d_cuda(x, self.conv1d.weight, self.conv1d.stride[0], self.conv1d.dilation[0])