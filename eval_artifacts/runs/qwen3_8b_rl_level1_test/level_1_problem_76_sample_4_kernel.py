import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv1d with bias
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int dilation,
    int input_length,
    int output_length
) {
    int batch = blockIdx.x;
    int channel_out = blockIdx.y;
    int spatial_out = threadIdx.x;

    if (batch >= batch_size || channel_out >= out_channels || spatial_out >= output_length) return;

    int start = spatial_out * stride - (kernel_size - 1) * dilation;
    float sum = 0.0f;

    for (int c = 0; c < in_channels; ++c) {
        for (int k = 0; k < kernel_size; ++k) {
            int spatial_in = start + k * dilation;
            if (spatial_in >= 0 && spatial_in < input_length) {
                sum += input[batch * in_channels * input_length + c * input_length + spatial_in] * 
                       weight[channel_out * in_channels * kernel_size + c * kernel_size + k];
            }
        }
    }

    if (bias) {
        sum += bias[channel_out];
    }

    output[batch * out_channels * output_length + channel_out * output_length + spatial_out] = sum;
}

torch::Tensor conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int output_length = (input_length - (kernel_size - 1) * dilation) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    dim3 grid(batch_size, out_channels);
    dim3 block(output_length);

    conv1d_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        dilation,
        input_length,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int dilation);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv1d.weight
        bias = self.conv1d.bias
        return conv1d_cuda.conv1d_cuda(x, weight, bias, self.conv1d.stride[0], self.conv1d.dilation[0])