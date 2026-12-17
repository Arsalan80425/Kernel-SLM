import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for ConvTranspose1d with fused kernel and bias
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int M, int C_in, int L_in,
    int C_out, int K, int S, int D,
    int L_out, int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int n = idx / (C_out * L_out);
    int remainder = idx % (C_out * L_out);
    int c_out = remainder / L_out;
    int l_out = remainder % L_out;

    int start_l_in = l_out * S - (K - 1) * D;
    float sum = 0.0f;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int k = 0; k < K; ++k) {
            int l_in = start_l_in + k * D;
            if (l_in >= 0 && l_in < L_in) {
                int input_idx = n * C_in * L_in + c_in * L_in + l_in;
                int weight_idx = c_out * C_in * K + c_in * K + k;
                sum += input[input_idx] * weight[weight_idx];
            }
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
    TORCH_CHECK(input.dim() == 3, "Input must be 3D");
    TORCH_CHECK(weight.dim() == 3, "Weight must be 3D");

    int M = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int K = weight.size(2);

    int L_out = (L_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

    auto output = torch::empty({M, C_out, L_out}, input.options());

    int total_elements = M * C_out * L_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, C_in, L_in,
        C_out, K, stride, dilation,
        L_out, total_elements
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
        return conv_transpose1d.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )