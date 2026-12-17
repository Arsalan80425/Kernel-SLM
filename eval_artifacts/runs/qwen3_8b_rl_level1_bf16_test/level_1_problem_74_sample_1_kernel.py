import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int L_out,
    int C_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * L_out) return;

    int n = idx / (C_out * L_out);
    int c_out = (idx / L_out) % C_out;
    int l_out = idx % L_out;

    int c_in = c_out; // Assuming same channels in/out
    int l_in_start = (l_out - padding) / stride;
    int l_in_end = l_in_start + kernel_size;

    float sum = 0.0f;

    for (int l_in = l_in_start; l_in < l_in_end; ++l_in) {
        if (l_in < 0 || l_in >= L_out) continue;
        int input_idx = n * C_in * L_out + c_in * L_out + l_in;
        if (input_idx < N * C_in * L_out) {
            sum += input[input_idx] * weight[c_out * C_in + c_in];
        }
    }

    if (bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);

    int L_out = (L_in - padding) / stride + kernel_size;

    auto output = torch::empty({N, C_out, L_out}, input.options());

    int total_elements = N * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        L_out,
        C_out,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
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
        kernel_size = self.conv1d_transpose.kernel_size[0]
        stride = self.conv1d_transpose.stride[0]
        padding = self.conv1d_transpose.padding[0]
        dilation = self.conv1d_transpose.dilation[0]
        return conv_transpose_cuda.conv_transpose1d_cuda(x, weight, bias, kernel_size, stride, padding, dilation)