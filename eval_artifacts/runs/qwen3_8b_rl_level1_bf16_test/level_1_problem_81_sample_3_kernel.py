import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(const float* input, const float* weight, const float* bias, float* output,
                                        int M, int C_in, int H_in, int W_in, int K, int S, int P, int D,
                                        int C_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        int h_start = h_out * S - P;
        int w_start = w_out * S - P;

        for (int i = 0; i < K; ++i) {
            int h_in = h_start + i * D;
            for (int j = 0; j < K; ++j) {
                int w_in = w_start + j * D;

                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    sum += input[n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in] *
                           weight[c_out * C_in * K * K + c_in * K * K + i * K + j];
                }
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation) {
    int M = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int K = weight.size(2);
    int C_out = weight.size(0);

    int H_out = (H_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

    auto output = torch::empty({M, C_out, H_out, W_out}, input.options());

    int num_elements = M * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, C_in, H_in, W_in, K, stride, padding, dilation,
        C_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose2d_ext = load_inline(
    name='conv_transpose2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv_transpose2d.weight
        bias = self.conv_transpose2d.bias
        return conv_transpose2d_ext.conv_transpose2d_cuda(x, weight, bias, self.conv_transpose2d.stride[0], self.conv_transpose2d.padding[0], self.conv_transpose2d.dilation[0])