import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_length,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    int n = idx / (out_channels * output_length);
    int c_out = (idx / output_length) % out_channels;
    int l_out = idx % output_length;

    int l_in_start = l_out * stride - padding;
    int l_in_end = l_in_start + kernel_size;

    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int l_in_start_actual = l_in_start + c_in * dilation;
        if (l_in_start_actual < 0 || l_in_start_actual >= input_length) continue;
        for (int i = 0; i < kernel_size; ++i) {
            int l_in = l_in_start_actual + i * dilation;
            if (l_in < 0 || l_in >= input_length) continue;
            int input_idx = n * in_channels * input_length + c_in * input_length + l_in;
            int weight_idx = c_out * in_channels * kernel_size + c_in * kernel_size + i;
            sum += input[input_idx] * weight[weight_idx];
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);
    int output_length = (input_length + 2*padding - dilation*(kernel_size-1) -1)/stride +1;

    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size -1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_length,
        kernel_size,
        stride,
        padding,
        dilation,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation);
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
        return conv_transpose1d.conv_transpose1d_cuda(x, self.conv1d_transpose.weight, self.conv1d_transpose.stride[0], self.conv1d_transpose.padding[0], self.conv1d_transpose.dilation[0])