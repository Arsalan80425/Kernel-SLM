# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_margin_loss_kernel(const float* anchor, const float* positive, const float* negative, 
                                          float* output, int batch_size, int dim, float margin) {
    extern __shared__ float s_a_sum[];
    extern __shared__ float s_p_sum[];
    extern __shared__ float s_n_sum[];

    int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= batch_size) return;

    float a_sum = 0.0f;
    float p_sum = 0.0f;
    float n_sum = 0.0f;

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        a_sum += fabsf(anchor[sample_idx * dim + i]);
        p_sum += fabsf(positive[sample_idx * dim + i]);
        n_sum += fabsf(negative[sample_idx * dim + i]);
    }

    __shared__ float s_a_sum[256];
    __shared__ float s_p_sum[256];
    __shared__ float s_n_sum[256];

    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    s_a_sum[lane] = (wid == lane) ? a_sum : 0.0f;
    s_p_sum[lane] = (wid == lane) ? p_sum : 0.0f;
    s_n_sum[lane] = (wid == lane) ? n_sum : 0.0f;

    __syncthreads();

    for (int offset = 16; offset > 0; offset /= 2) {
        s_a_sum[lane] += s_a_sum[lane + offset];
        s_p_sum[lane] += s_p_sum[lane + offset];
        s_n_sum[lane] += s_n_sum[lane + offset];
        __syncthreads();
    }

    if (lane == 0) {
        s_a_sum[0] /= blockDim.x;
        s_p_sum[0] /= blockDim.x;
        s_n_sum[0] /= blockDim.x;
    }
    __syncthreads();

    float loss = max(0.0f, (s_a_sum[0] - s_p_sum[0]) - s_n_sum[0] + margin);
    s_a_sum[0] += loss;

    __syncthreads();

    if (lane == 0) {
        s_a_sum[0] /= blockDim.x;
    }

    if (threadIdx.x == 0) {
        *output = s_a_sum[0] / batch_size;
    }
}

torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int dim = anchor.size(1);
    torch::Tensor output = torch::empty(1, anchor.options());

    const int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;

    size_t shared_mem_size = 256 * sizeof(float) * 3;
    triplet_margin_loss_kernel<<<grid_size, block_size, shared_mem_size>>>(
        anchor.contiguous().data_ptr<float>(),
        positive.contiguous().data_ptr<float>(),
        negative.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        dim,
        margin
    );

    return output;
}
"""

cpp_src = """
torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);
"""

# Load the CUDA extension
triplet_loss = load_inline(
    name='triplet_loss',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triplet_margin_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        return triplet_loss.triplet_margin_loss_cuda(anchor, positive, negative, self.margin)