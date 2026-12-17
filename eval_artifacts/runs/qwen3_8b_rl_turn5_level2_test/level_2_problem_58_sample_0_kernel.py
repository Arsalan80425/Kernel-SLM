```python
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d + LogSumExp + HardSwish + Sub + Clamp
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_transpose_logsumexp_hardswish_sub_clamp_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int input_depth, int input_height, int input_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_depth, int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    int b = idx / (out_channels * output_depth * output_height * output_width);
    int remaining = idx % (out_channels * output_depth * output_height * output_width);
    int c = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int od = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int oh = remaining / output_width;
    int ow = remaining % output_width;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    // Calculate input spatial positions contributing to output (od, oh, ow)
    int id_start = (od - padding_d) / stride_d;
    int ih_start = (oh - padding_h) / stride_h;
    int iw_start = (ow - padding_w) / stride_w;

    for (int id = id_start; id < id_start + kernel_d; ++id) {
        for (int ih = ih_start; ih < ih_start + kernel_h; ++ih) {
            for (int iw = iw_start; iw < iw_start + kernel_w; ++iw) {
                if (id < input_depth && ih < input_height && iw < input_width) {
                    int input_idx = b * in_channels * input_depth * input_height * input_width +
                                   c * input_depth * input_height * input_width +
                                   id * input_height * input_width +
                                   ih * input_width +
                                   iw;
                    float val = input[input_idx] * weight[c * kernel_d * kernel_h * kernel_w + 
                                                       (id - id_start) * kernel_h * kernel_w +
                                                       (ih - ih_start) * kernel_w +
                                                       (iw - iw_start)];
                    max_val = fmaxf(max_val, val);
                    sum_val += expf(val - max_val);
                }
            }
        }
    }

    float log_sum = logf(sum_val) + max_val;
    float hardswish = log_sum * (fminf(fmaxf(log_sum + 3.0f, 0.0f), 6.0f)) / 6.0f;
    hardswish -= bias[0];
    hardswish = fmaxf(fminf(hardswish, 1.0f), -1.0f);

    int output_idx = b * out_channels * output_depth * output_height * output_width +
                     c * output_depth * output_height * output_width +
                     od * output_height * output_width +
                     oh * output_width +
                     ow;
    output[output_idx] = hardswish;
}

torch::Tensor conv_transpose_logsumexp_hardswish_sub_clamp_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int out_channels
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - 1) * stride_d + kernel_d - 2 * padding_d;
    int output_height = (input_height - 1) * stride_h + kernel_h - 2 * padding_h;
    int output_width = (input_width - 1) * stride_w + kernel_w - 2 * padding_w;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * out_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_logsumexp_hardswish_sub_clamp_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_depth, input_height, input_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_logsumexp_hardswish_sub_clamp_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int out_channels
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_logsumexp_hardswish_sub_clamp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        return fused_ops.conv_transpose_logsumexp_hardsw