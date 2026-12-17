import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d, ReLU, and HardSwish
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_relu_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int channels,
    int kernel_h,
    int kernel_w
) {
    int idx = blockIdx.x;
    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder = remainder % (H * W);
    int h = remainder / W;
    int w = remainder % W;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int ih = h + kh * dilation;
            int iw = w + kw * dilation;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                int input_idx = n * C * H * W + c * H * W + ih * W + iw;
                sum += input[input_idx];
            }
        }
    }
    sum *= (1.0f / (kernel_h * kernel_w));

    float val = sum;
    val = fmaxf(0.0f, val); // ReLU
    val = val * fminf(1.0f, fmaxf(0.0f, (val + 3.0f) / 6.0f)); // HardSwish

    int output_idx = n * channels * H * W + c * H * W + h * W + w;
    output[output_idx] = val;
}

torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int channels = weight.size(0);
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    auto output = torch::empty_like(input);
    int total_elements = N * channels * H * W;

    fused_conv_relu_hardswish_kernel<<<total_elements, 256>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding, dilation,
        channels, kernel_h, kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        return fused_ops.fused_conv_relu_hardswish_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            kernel_size, 
            stride, 
            padding, 
            dilation
        )