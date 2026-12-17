import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + ReLU + AddBias
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_conv_transpose_relu_add_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C, int H_in, int W_in,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int out_h, int out_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * out_h * out_w) return;

    int n = idx / (C * out_h * out_w);
    int remainder = idx % (C * out_h * out_w);
    int c = remainder / (out_h * out_w);
    remainder %= (out_h * out_w);
    int i = remainder / out_w;
    int j = remainder % out_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int ih = i * stride_h - kh;
        if (ih < 0 || ih >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int jw = j * stride_w - kw;
            if (jw < 0 || jw >= W_in) continue;
            int input_idx = n * C * H_in * W_in + c * H_in * W_in + ih * W_in + jw;
            sum += input[input_idx] * weight[c * kernel_h * kernel_w + kh * kernel_w + kw];
        }
    }

    sum = fmaxf(sum, 0.0f);
    sum += bias[c];
    output[idx] = sum;
}

torch::Tensor fused_conv_transpose_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int out_h = (H_in - 1) * stride_h + kernel_h;
    int out_w = (W_in - 1) * stride_w + kernel_w;

    auto output = torch::empty({N, C, out_h, out_w}, input.options());

    int total_elements = N * C * out_h * out_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_relu_add_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in,
        kernel_h, kernel_w,
        stride_h, stride_w,
        out_h, out_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_relu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        return fused_ops.fused_conv_transpose_relu_add_cuda(
            x, self.conv.weight, self.bias, kernel_h, kernel_w, stride_h, stride_w
        )