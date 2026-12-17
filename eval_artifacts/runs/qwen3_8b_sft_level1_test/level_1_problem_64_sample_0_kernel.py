import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int input_batch,
    int input_channels,
    int input_length,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int num_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate output dimensions
    int out_len = (input_length - 1) * stride + kernel_size - 2 * padding + output_padding + 1;
    int batch = idx / (output_channels * out_len);
    int remaining = idx % (output_channels * out_len);
    int ch_out = remaining / out_len;
    int pos = remaining % out_len;

    // Calculate input window start
    int start = (pos - padding) / stride;
    int end = start + kernel_size;

    // Calculate sum
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        if (i >= 0 && i < input_length) {
            int input_idx = batch * input_channels * input_length + ch_out * input_channels / groups * input_length + i;
            sum += input[input_idx] * weight[(ch_out * input_channels / groups) * kernel_size + (i - start)];
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[ch_out * groups];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_length = input.size(2);
    int output_channels = weight.size(0);
    int kernel_size = weight.size(1);

    int out_len = (input_length - 1) * stride + kernel_size - 2 * padding + output_padding + 1;
    auto output = torch::empty({input_batch, output_channels, out_len}, input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input_batch,
        input_channels,
        input_length,
        output_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        num_elements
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
    int output_padding,
    int groups
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.empty(0),
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0],
            self.conv1d_transpose.groups
        )