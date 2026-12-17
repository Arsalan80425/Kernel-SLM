import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + HardSwish + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_hardswish_relu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int B, int C, int H, int W, int kernel_size,
    int stride, int padding, int dilation, int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H * W) return;

    // Calculate output indices
    int b = idx / (C * H * W);
    int rem = idx % (C * H * W);
    int c = rem / (H * W);
    rem %= H * W;
    int h = rem / W;
    int w = rem % W;

    // Calculate input indices
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int c_in = c * groups + g;
        int input_h_end = input_h_start + kernel_size * dilation;
        int input_w_end = input_w_start + kernel_size * dilation;

        for (int i = input_h_start; i < input_h_end; i += dilation) {
            for (int j = input_w_start; j < input_w_end; j += dilation) {
                if (i >= 0 && i < H && j >= 0 && j < W) {
                    int input_idx = b * C * H * W + c_in * H * W + i * W + j;
                    sum += input[input_idx] * weight[g * C * kernel_size * kernel_size + (i - input_h_start) / dilation * kernel_size + (j - input_w_start) / dilation];
                }
            }
        }
    }

    sum += bias[c];
    float x = sum / groups;

    // HardSwish and ReLU
    x = fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) * x / 6.0f;
    x = fmaxf(0.0f, x);

    int output_idx = b * C * H * W + c * H * W + h * W + w;
    output[output_idx] = x;
}

torch::Tensor fused_conv_hardswish_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation, int groups
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({B, C, H, W}, input.options());

    int total_elements = B * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_hardswish_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W,
        kernel_size, stride, padding, dilation, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_hardswish_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation, int groups
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_hardswish_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_hardswish_relu_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.stride[0],
            self.conv.padding[0], self.conv.dilation[0],
            self.conv.groups
        )