import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for optimized Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, const float* bias,
                              float* output, int N, int C, int H, int W, int K,
                              int H_out, int W_out, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * K * H_out * W_out) return;

    int n = idx / (K * H_out * W_out);
    int remaining = idx % (K * H_out * W_out);
    int k = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                int h_in = h_start + kh * dilation;
                int w_in = w_start + kw * dilation;
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int input_idx = n * C * H * W + c * H * W + h_in * W + w_in;
                    sum += input[input_idx] * weight[c * K * K + kh * K + kw];
                }
            }
        }
    }
    sum += (bias ? bias[k] : 0.0f);
    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int K = weight.size(2);
    int H_out = (H + 2 * padding - dilation * (K - 1)) / stride + 1;
    int W_out = (W + 2 * padding - dilation * (K - 1)) / stride + 1;

    auto output = torch::empty({N, K, H_out, W_out}, input.options());
    int total_elements = N * K * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W, K,
        H_out, W_out,
        stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_extension.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )