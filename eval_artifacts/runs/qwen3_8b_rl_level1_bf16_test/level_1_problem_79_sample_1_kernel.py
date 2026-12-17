import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose_1d_kernel(
    const float *input,
    const float *weight,
    const float *bias,
    float *output,
    int input_length,
    int output_length,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int num_channels,
    int out_channels,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    int batch = idx / (out_channels * output_length);
    int remaining = idx % (out_channels * output_length);
    int channel_out = remaining / output_length;
    int output_pos = remaining % output_length;

    int start = output_pos * stride - padding;
    float sum = 0.0f;

    for (int c = 0; c < num_channels; ++c) {
        int input_start = start + c * dilation;
        if (input_start < 0 || input_start >= input_length) continue;

        for (int k = 0; k < kernel_size; ++k) {
            int input_k = input_start + k * dilation;
            if (input_k < 0 || input_k >= input_length) continue;

            int input_idx = batch * num_channels * input_length + c * input_length + input_k;
            int weight_idx = c * out_channels * kernel_size + channel_out * kernel_size + k;
            float val = input[input_idx] * weight[weight_idx];
            sum += val;
        }
    }

    if (bias) sum += bias[channel_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose_1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int input_length = input.size(2);
    int output_length = (input_length - 1) * stride + kernel_size - 2 * padding + dilation * (kernel_size - 1) + 1;
    int num_channels = input.size(1);
    int out_channels = weight.size(0);
    int batch_size = input.size(0);

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_length,
        output_length,
        kernel_size,
        stride,
        padding,
        dilation,
        num_channels,
        out_channels,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose_extension = load_inline(
    name='conv_transpose_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_extension.conv_transpose_1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.tensor([], device=x.device),
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )