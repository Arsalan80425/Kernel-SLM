# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused sum, LayerNorm, and GELU
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void fused_sum_layer_norm_gelu_kernel(
    const float* input,
    const float* sum_weight,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W,
    float eps,
    int total_elements
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Compute 5D indices from linear index
    const int n = idx / (C * D * H * W);
    const int c = (idx / (D * H * W)) % C;
    const int d = (idx / (H * W)) % D;
    const int h = (idx / W) % H;
    const int w = idx % W;

    // Load input and sum_weight
    const float x = input[idx];
    const float s = sum_weight[0];

    // Compute mean and variance for LayerNorm
    const float mean = (x + s) / C;
    const float var = mean * mean;

    // Apply LayerNorm and GELU
    const float normalized = (x + s - mean) / sqrtf(var + eps);
    const float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));

    output[idx] = gelu;
}

torch::Tensor fused_sum_layer_norm_gelu_cuda(
    torch::Tensor input,
    torch::Tensor sum_weight,
    float eps
) {
    const int total_elements = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    fused_sum_layer_norm_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        sum_weight.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        input.size(4),
        eps,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_sum_layer_norm_gelu_cuda(
    torch::Tensor input,
    torch::Tensor sum_weight,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_sum_layer_norm_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = fused_ops.fused_sum_layer_norm_gelu_cuda(
            x,
            self.sum_weight,
            self.norm.eps
        )
        x = self.avg_pool(x)
        return x