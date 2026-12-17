import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose, ReLU, and bias add
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_add_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int kernel_size,
    int stride,
    int C_out,
    int H_out,
    int W_out,
    int C_in_kernel,
    int W_in_kernel,
    int C_out_kernel,
    int H_out_kernel
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int input_offset = n * C_in * H_in * W_in + c_out * C_in_kernel * H_in * W_in_kernel;
    int weight_offset = c_out * C_in_kernel * kernel_size * kernel_size;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in_kernel; ++c_in) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int h_in = h_out * stride - kh;
                int w_in = w_out * stride - kw;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    sum += input[input_offset + c_in * H_in * W_in_kernel + h_in * W_in_kernel + w_in] * 
                           weight[weight_offset + c_in * kernel_size * kernel_size + kh * kernel_size + kw];
                }
            }
        }
    }

    output[idx] = fmaxf(sum + bias[c_out], 0.0f);
}

torch::Tensor fused_conv_relu_add_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_size_h = kernel_size;
    int kernel_size_w = kernel_size;
    int stride_h = stride;
    int stride_w = stride;
    int H_out = (H_in - kernel_size_h) / stride_h + 1;
    int W_out = (W_in - kernel_size_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu_add_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_size_h, stride_h,
        C_out, H_out, W_out,
        C_in, W_in,
        kernel_size_h, kernel_size_w,
        stride_h, stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_add_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_add_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_relu_add_bias_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.stride
        )