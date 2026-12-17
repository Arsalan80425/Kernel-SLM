import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int B,
    int C_in,
    int H_out,
    int W_out,
    int C_out,
    int H_in,
    int W_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    bool has_bias,
    const float* bias
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= B * C_out * H_out * W_out) return;

    int b = index / (C_out * H_out * W_out);
    int remainder = index % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in_start = h_out * stride_h - kh + pad_h;
            if (h_in_start < 0 || h_in_start >= H_in) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in_start = w_out * stride_w - kw + pad_w;
                if (w_in_start < 0 || w_in_start >= W_in) continue;
                int input_idx = b * C_in * H_in * W_in + c_in * H_in * W_in + h_in_start * W_in + w_in_start;
                int weight_idx = c_in * C_out * kernel_h * kernel_w + c_out * kernel_h * kernel_w + kh * kernel_w + kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    if (has_bias) sum += bias[c_out];
    output[index] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int H_out = (H_in + 2 * pad_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    bool has_bias = bias.defined();
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B,
        C_in,
        H_out,
        W_out,
        C_out,
        H_in,
        W_in,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        has_bias,
        has_bias ? bias.const_data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int pad_h, int pad_w);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([]),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1]
        )