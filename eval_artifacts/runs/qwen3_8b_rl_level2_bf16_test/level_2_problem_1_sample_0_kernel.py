import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d + ReLU + Bias
source = """
#include <torch/extension.h>

__global__ void conv_transpose_relu_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Decompose index into n, c_out, h_out, w_out
    const int n = idx / (C_out * H_out * W_out);
    const int rem = idx % (C_out * H_out * W_out);
    const int c_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    const int h_out = rem / W_out;
    const int w_out = rem % W_out;

    // Calculate input indices
    const int h_in_start = h_out * stride_h - padding_h;
    const int w_in_start = w_out * stride_w - padding_w;
    const int h_in_end = h_in_start + kernel_h * dilation_h;
    const int w_in_end = w_in_start + kernel_w * dilation_w;

    float sum = 0.0f;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int h_in = h_in_start; h_in < h_in_end; h_in += dilation_h) {
            for (int w_in = w_in_start; w_in < w_in_end; w_in += dilation_w) {
                const int input_idx = n * C_in * H_in * W_in +
                                     c_in * H_in * W_in +
                                     h_in * W_in +
                                     w_in;
                sum += input[input_idx] * weight[c_in * C_out + c_out];
            }
        }
    }

    // Apply ReLU and add bias
    sum = fmaxf(sum, 0.0f) + bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose_relu_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    const int N = input.size(0);
    const int C_in = input.size(1);
    const int H_in = input.size(2);
    const int W_in = input.size(3);
    const int C_out = weight.size(0);
    const int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int total_elements = output.numel();
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_relu_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, H_out, W_out,
        kernel_h, kernel_w, stride_h, stride_w,
        padding_h, padding_w, dilation_h, dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_relu_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int dilation_h, int dilation_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_relu_bias_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        padding_h = self.conv.padding[0]
        padding_w = self.conv.padding[1]
        dilation_h = self.conv.dilation[0]
        dilation_w = self.conv.dilation[1]

        return conv_ext.conv_transpose_relu_bias_cuda(
            x,
            self.conv.weight,
            self.bias,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w
        )