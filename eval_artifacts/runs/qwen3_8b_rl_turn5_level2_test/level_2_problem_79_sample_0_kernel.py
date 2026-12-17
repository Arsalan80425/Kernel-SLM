# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void conv_mult_inst_norm_clamp_max_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int D, int H, int W, 
    int kernel_size, int stride, int padding, int dilation,
    float clamp_min, float clamp_max, int M, int K) {
    
    extern __shared__ float sdata[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    // Convolution
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_d = h + kh - padding;
            int input_h = h + kh - padding;
            int input_w = w + kw - padding;
            if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                sum += input[n * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w];
            }
        }
    }
    sum *= weight[c * K + (kh * kernel_size + kw)] * bias[c];

    // Instance Norm
    float mean = sum / kernel_size;
    float var = sum * sum / kernel_size - mean * mean;
    float inv_std = __inv_sqrt_rn(var + 1e-5);

    // Clamp and Max
    float val = fmaxf(fminf(mean * inv_std, clamp_max), clamp_min);
    output[idx] = val;
}

torch::Tensor conv_mult_inst_norm_clamp_max_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    float clamp_min, float clamp_max) {
    
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int M = weight.size(0);
    int K = weight.size(1);

    auto output = torch::empty({N, M, H, W}, input.options());
    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_mult_inst_norm_clamp_max_kernel<<<grid_size, block_size, 1024>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride, padding, dilation,
        clamp_min, clamp_max,
        M, K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_mult_inst_norm_clamp_max_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    float clamp_min, float clamp_max);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_mult_inst_norm_clamp_max_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return conv_ext.conv_mult_inst_norm_clamp_max_cuda(
            x, self.multiplier, self.instance_norm.weight,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0], self.conv.dilation[0],
            self.clamp_min, self.clamp_max
        )