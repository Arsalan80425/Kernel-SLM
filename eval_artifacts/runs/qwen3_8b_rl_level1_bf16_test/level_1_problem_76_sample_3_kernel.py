import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 1D convolution
source = """
#include <torch/extension.h>

__global__ void fused_conv1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int dilation,
    bool use_bias,
    const float* bias,
    int batch_size,
    int input_length,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_length) return;

    // Calculate output indices
    int b = idx / (output_channels * output_length);
    int remaining = idx % (output_channels * output_length);
    int c_out = remaining / output_length;
    int l_out = remaining % output_length;

    // Calculate input start position
    int l_in_start = l_out * stride - dilation * (kernel_size - 1);
    int l_in_end = l_in_start + kernel_size * dilation;

    // Compute sum of weighted elements
    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int l_in = l_in_start + k * dilation;
        if (l_in >= 0 && l_in < input_length) {
            int input_idx = b * input_channels * input_length + c_in * input_length + l_in;
            sum += weight[k] * input[input_idx];
        }
    }

    // Apply bias if needed
    if (use_bias) sum += bias[c_out];

    output[idx] = sum;
}

torch::Tensor fused_conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int dilation
) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int input_length = input.size(2);
    int output_length = (input_length - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({input.size(0), output_channels, output_length}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_size,
        stride,
        dilation,
        bias.defined(),
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        input.size(0),
        input_length,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int dilation);
"""

# Load the CUDA extension
fused_conv1d = load_inline(
    name='fused_conv1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv1d.fused_conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0),
            self.conv1d.stride[0],
            self.conv1d.dilation[0]
        )