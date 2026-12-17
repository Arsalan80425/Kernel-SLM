# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + HardSwish + ReLU
source = """
#include <torch/extension.h>

__global__ void conv_hardswish_relu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int B, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int output_h, int output_w,
    int C_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * output_h * output_w) return;

    // Calculate output indices
    int b = idx / (C_out * output_h * output_w);
    int c_out = (idx / (output_h * output_w)) % C_out;
    int h_out = (idx / output_w) % output_h;
    int w_out = idx % output_w;

    // Calculate input window
    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;
    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W) continue;

            int c_in = c_out;
            int input_idx = b * C * H * W + c_in * H * W + h_in * W + w_in;
            sum += input[input_idx];
        }
    }

    // Conv2d output
    int output_idx = b * C_out * output_h * output_w + c_out * output_h * output_w + h_out * output_w + w_out;
    float val = sum * weight[c_out * C * kernel_h * kernel_w] + bias[c_out];
    output[output_idx] = __fdividef(val, 6.0f) * (val + 3.0f) * (val > 0.0f) * (val > -3.0f);
}

torch::Tensor conv_hardswish_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    int C_out = weight.size(0);
    int kernel_size = weight.size(1);
    
    int H_out = (H + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());
    
    int total_elements = B * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_hardswish_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w,
        H_out, W_out,
        C_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_hardswish_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_hardswish_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return conv_ext.conv_hardswish_relu_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1]
        )