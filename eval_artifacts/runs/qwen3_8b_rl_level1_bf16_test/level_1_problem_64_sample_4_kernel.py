import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int L_in,
    int L_out,
    int num_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int b = idx / (out_channels * L_out);
    int remaining = idx % (out_channels * L_out);
    int c = remaining / L_out;
    int l_out = remaining % L_out;

    int g = c / groups;
    int c_in = c % groups;

    float sum = 0.0f;
    int start_l_in = (l_out - kernel_size) * stride - padding;
    for (int k = 0; k < kernel_size; ++k) {
        int l_in = start_l_in + k;
        if (l_in >= 0 && l_in < L_in) {
            int input_idx = b * in_channels * L_in + c_in * L_in + l_in;
            sum += input[input_idx];
        }
    }

    sum *= weight[g * in_channels * out_channels + c_in * out_channels + c];
    sum += bias[g * out_channels + c] if bias != nullptr else 0.0f;
    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int L_in = input.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int groups = in_channels / out_channels;

    int L_out = (L_in + 2 * padding - output_padding) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, L_out}, input.options());

    int num_elements = batch_size * out_channels * L_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        L_in,
        L_out,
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
    int output_padding
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.empty(0),
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0]
        )