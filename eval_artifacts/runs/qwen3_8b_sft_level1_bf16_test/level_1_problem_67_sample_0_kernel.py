import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv1d
source = """
#include <torch/extension.h>

__global__ void fused_conv1d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int L_in,
    int C_out, int K, int S, int P,
    int D, int G
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * L_out) return;

    int n = index / (C_out * L_out);
    int remainder = index % (C_out * L_out);
    int c_out = remainder / L_out;
    int l_out = remainder % L_out;

    int g = c_out / (C_out / G);
    int c_in_group = C_in / G;
    int c_out_group = C_out / G;
    int c_in = g * c_in_group + (c_out % (C_out / G)) * c_in_group;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int l_in_start = l_out * S - P - k * D;
        if (l_in_start < 0 || l_in_start >= L_in) continue;
        int c_in_idx = c_in * K + k;
        sum += input[n * C_in * L_in + c_in_idx * L_in + l_in_start];
    }

    int c_out_idx = c_out * G + g * (C_out / G);
    sum *= weight[c_out_idx * K];
    if (bias) sum += bias[c_out_idx];
    output[n * C_out * L_out + c_out * L_out + l_out] = sum;
}

torch::Tensor fused_conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int K = kernel_size;
    int S = stride;
    int P = padding;
    int D = dilation;
    int G = groups;

    int L_out = (L_in + 2 * P - D * (K - 1)) / S + 1;
    auto output = torch::empty({N, C_out, L_out}, input.options());

    int total_elements = N * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, L_in,
        C_out, K, S, P,
        D, G
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation, int groups);
"""

# Compile and load the CUDA extension
fused_conv1d = load_inline(
    name='fused_conv1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv1d.fused_conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0),
            self.conv1d.kernel_size[0],
            self.conv1d.stride[0],
            self.conv1d.padding[0],
            self.conv1d.dilation[0],
            self.conv1d.groups
        )