# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv+ReLU+HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_act_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        // ReLU
        val = fmaxf(0.0f, val);
        // HardSwish
        float tmp = val + 3.0f;
        tmp = fminf(tmp, 6.0f);
        tmp = fmaxf(tmp, 0.0f);
        output[idx] = val * tmp / 6.0f;
    }
}

torch::Tensor fused_act_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_act_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_act_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_act = load_inline(
    name='fused_act',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_act_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        return fused_act.fused_act_cuda(x)