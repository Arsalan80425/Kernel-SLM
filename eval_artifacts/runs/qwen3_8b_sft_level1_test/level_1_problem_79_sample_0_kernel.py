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
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int input_length,
    int output_length,
    int B,
    int C_out,
    int C_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * output_length) return;

    int batch_idx = idx / (C_out * output_length);
    int remainder = idx % (C_out * output_length);
    int channel_idx = remainder / output_length;
    int pos_idx = remainder % output_length;

    int input_start = batch_idx * C_in * input_length;
    int output_start = batch_idx * C_out * output_length;
    int c_in_start = channel_idx * C_in / C_out;

    float sum = 0.0f;

    for (int c_in = c_in_start; c_in < c_in_start + C_in / C_out; ++c_in) {
        int weight_offset = channel_idx * C_in * kernel_size + c_in * kernel_size;
        for (int k = 0; k < kernel_size; ++k) {
            int input_pos = pos_idx - k * dilation + padding;
            if (input_pos >= 0 && input_pos < input_length) {
                sum += input[input_start + c_in * input_length + input_pos] * weight[weight_offset + k];
            }
        }
    }

    if (bias) sum += bias[channel_idx];

    output[output_start + channel_idx * output_length + pos_idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int input_length = input.size(2);
    int kernel_size = weight.size(2);
    int C_out = weight.size(0);
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({B, C_out, output_length}, input.options());

    int total_elements = B * C_out * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        C_in,
        C_out,
        kernel_size,
        stride,
        padding,
        dilation,
        input_length,
        output_length,
        B,
        C_out,
        C_in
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
            x,
            weight,
            bias if self.conv1d_transpose.bias is not None else torch.empty(0),
            self.conv1d_transpose.stride,
            self.conv1d_transpose.padding,
            self.conv1d_transpose.dilation
        )