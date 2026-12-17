import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int L_in,
    int C_out,
    int L_out,
    int stride,
    int padding,
    int dilation
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * L_out) return;

    // Decompose index into n, c_out, d_out
    int n = index / (C_out * L_out);
    int remainder = index % (C_out * L_out);
    int c_out = remainder / L_out;
    int d_out = remainder % L_out;

    // Calculate input window start
    int d_in_start = d_out * stride - padding;
    int d_in_end = d_in_start + 3 * dilation;

    // Check if window is within bounds
    if (d_in_start < 0 || d_in_end > L_in) {
        output[index] = 0.0f;
        return;
    }

    float sum = 0.0f;
    for (int d_in = d_in_start; d_in < d_in_end; d_in += dilation) {
        int c_in = c_out % C_in;
        int kernel_offset = (c_out / C_in) * 3;
        int w = (d_in - d_in_start) / dilation;
        sum += input[n * C_in * L_in + c_in * L_in + d_in] * weight[kernel_offset + w];
    }

    if (bias) {
        sum += bias[c_out];
    }

    output[index] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int L_out = (L_in - 1) * stride + 2 * padding + 1;

    auto output = torch::empty({N, C_out, L_out}, input.options());

    int total_elements = N * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, L_in, C_out, L_out, stride, padding, dilation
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
    int dilation
);
"""

conv_transpose1d_cuda = load_inline(
    name='conv_transpose1d_cuda',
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
        return conv_transpose1d_cuda.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.tensor([], device=x.device),
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )