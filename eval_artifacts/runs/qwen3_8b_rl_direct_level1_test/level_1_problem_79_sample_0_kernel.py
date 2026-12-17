import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int input_length,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    int b = idx / (out_channels * output_length);
    int remaining = idx % (out_channels * output_length);
    int c_out = remaining / output_length;
    int l_out = remaining % output_length;

    int start_l_in = l_out * stride - padding;
    int end_l_in = start_l_in + kernel_size * dilation;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int k = 0; k < kernel_size; ++k) {
            int l_in = start_l_in + k * dilation;
            if (l_in >= 0 && l_in < input_length) {
                int input_idx = b * in_channels * input_length + c_in * input_length + l_in;
                int weight_idx = c_out * in_channels * kernel_size + c_in * kernel_size + k;
                float val = input[input_idx] * weight[weight_idx];
                sum += val;
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    int output_idx = b * out_channels * output_length + c_out * output_length + l_out;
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
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, weight.size(0), output_length}, input.options());

    int total_elements = batch_size * weight.size(0) * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        batch_size,
        in_channels,
        weight.size(0),
        kernel_size,
        stride,
        padding,
        dilation,
        input_length,
        output_length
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
        return conv_transpose1d.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.tensor([]),
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )