import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused conv + leaky_relu + gelu
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_conv_leaky_gelu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int H, int W,
    int kernel_size, int stride, int padding, int dilation,
    float negative_slope) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder = remainder % (H * W);
    int h = remainder / W;
    int w = remainder % W;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_start = h - kernel_size/2 + kh;
        if (h_start < 0 || h_start >= H) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_start = w - kernel_size/2 + kw;
            if (w_start < 0 || w_start >= W) continue;
            
            int input_h = h_start * dilation + kh;
            int input_w = w_start * dilation + kw;
            
            if (input_h < 0 || input_h >= H || input_w < 0 || input_w >= W) continue;
            
            int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
            sum += input[input_idx];
        }
    }
    
    float conv_out = (bias[c] + sum) * weight[c];
    float relu6 = fminf(fmaxf(conv_out, 0.0f), 6.0f);
    float gelu = 0.5f * conv_out * (1.0f + tanhf(0.7978845608f * (conv_out + 0.044715f * conv_out * conv_out * conv_out)));
    output[idx] = (conv_out > 0.0f) ? gelu : negative_slope * gelu;
}

torch::Tensor fused_conv_leaky_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    float negative_slope) {
    
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_leaky_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), N, C, H, W,
        kernel_size, stride, padding, dilation, negative_slope
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_leaky_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    float negative_slope);
"""

# Compile and load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_leaky_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, x):
        return fused_ops.fused_conv_leaky_gelu_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0], self.conv.dilation[0],
            self.leaky_relu.negative_slope
        )