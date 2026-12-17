import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv1d
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, const float* bias, float* output, 
                             int batch_size, int in_channels, int kernel_size, int stride, int padding, 
                             int dilation, int out_channels, int input_length, int output_length) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_length) return;

    int batch = index / (out_channels * output_length);
    int remainder = index % (out_channels * output_length);
    int channel = remainder / output_length;
    int output_pos = remainder % output_length;

    int start = output_pos * stride - padding;
    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int input_pos = start + i * dilation;
        if (input_pos >= 0 && input_pos < input_length) {
            sum += input[batch * in_channels * input_length + channel * input_length + input_pos] * 
                   weight[channel * out_channels + i * in_channels + channel];
        }
    }

    sum += bias[channel];
    output[batch * out_channels * output_length + channel * output_length + output_pos] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_size, int stride, int padding, int dilation) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int out_channels = weight.size(0);
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        out_channels,
        input_length,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_size, int stride, int padding, int dilation);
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
            self.conv1d.bias if self.conv1d.bias is not None else torch.tensor([], device=x.device),
            self.conv1d.kernel_size[0],
            self.conv1d.stride[0],
            self.conv1d.padding[0],
            self.conv1d.dilation[0]
        )