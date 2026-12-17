import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int M, int C_in, int C_out,
    int L_in, int L_out,
    int kernel_size, int stride, int padding, int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * L_out) return;

    int batch = idx / (C_out * L_out);
    int remainder = idx % (C_out * L_out);
    int channel = remainder / L_out;
    int l_out = remainder % L_out;

    float sum = 0.0f;

    // Calculate start and end positions in input
    int start = l_out * stride - padding;
    int end = start + kernel_size * dilation;

    for (int k = start; k < end; k += dilation) {
        if (k < 0 || k >= L_in) continue;
        int l_in = k;
        sum += input[batch * C_in * L_in + channel * L_in + l_in] * weight[channel * kernel_size + (l_out - l_in) / dilation];
    }

    output[idx] = sum + (bias ? bias[channel] : 0.0f);
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    int M = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int kernel_size = weight.size(1);
    int L_out = (L_in - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({M, C_out, L_out}, input.options());

    int num_elements = M * C_out * L_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, C_in, C_out, L_in, L_out,
        kernel_size, stride, padding, dilation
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