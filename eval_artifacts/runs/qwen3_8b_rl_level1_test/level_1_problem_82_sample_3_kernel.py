import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution and bias
source = """
#include <torch/extension.h>

__global__ void depthwise_conv_kernel(const float* input, float* output, int N, int C, int H_in, int W_in, 
                                      int H_out, int W_out, int kernel_size, int stride, int padding, 
                                      float* bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    int b = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    int start_h = i * stride - padding;
    int start_w = j * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h = start_h + kh;
            int w = start_w + kw;
            if (h >= 0 && h < H_in && w >= 0 && w < W_in) {
                sum += input[b * C * H_in * W_in + c * H_in * W_in + h * W_in + w];
            }
        }
    }

    output[idx] = sum * bias[c];
}

torch::Tensor depthwise_conv_cuda(torch::Tensor input, int kernel_size, int stride, int padding, bool has_bias, 
                                  torch::Tensor bias) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int num_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        kernel_size, stride, padding,
        has_bias ? bias.data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv_cuda(torch::Tensor input, int kernel_size, int stride, int padding, bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
depthwise_conv_extension = load_inline(
    name='depthwise_conv_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv_extension.depthwise_conv_cuda(
            x, 
            self.conv2d.kernel_size[0], 
            self.conv2d.stride[0], 
            self.conv2d.padding[0], 
            self.conv2d.bias is not None, 
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0)
        )