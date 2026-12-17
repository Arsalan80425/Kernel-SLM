import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + min + tanh operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_tanh_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int N, int C, int H, int W,
    int out_channels, int kernel_size,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_h, int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_channels * output_h * output_w) return;

    int n = idx / (out_channels * output_h * output_w);
    int remainder = idx % (out_channels * output_h * output_w);
    int c_out = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int h_out = remainder / output_w;
    int w_out = remainder % output_w;

    float min_val = INFINITY;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_out * stride_h - padding_h + kh;
        if (h_in < 0 || h_in >= H) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_out * stride_w - padding_w + kw;
            if (w_in < 0 || w_in >= W) continue;
            float val = input[n * C * H * W + c_in * H * W + h_in * W + w_in];
            val = val * weight[c_in * out_channels * kernel_size * kernel_size + c_out * kernel_size * kernel_size + kh * kernel_size + kw];
            val += bias[c_out];
            min_val = fminf(min_val, val);
        }
    }

    float tanh_val = tanhf(min_val);
    output[idx] = tanhf(tanh_val);
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int out_channels = weight.size(0);
    int kernel_size_h = kernel_size;
    int kernel_size_w = kernel_size;
    int stride_h = stride;
    int stride_w = stride;
    int padding_h = padding;
    int padding_w = padding;

    int output_h = (H + 2 * padding_h - kernel_size_h) / stride_h + 1;
    int output_w = (W + 2 * padding_w - kernel_size_w) / stride_w + 1;

    auto output = torch::empty({input.size(0), out_channels, output_h, output_w}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_min_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input.size(0), C, H, W,
        out_channels, kernel_size,
        stride_h, stride_w,
        padding_h, padding_w,
        output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_min_tanh_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )