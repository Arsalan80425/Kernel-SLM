import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, Swish, and scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_swish_scale_kernel(const float* input, const float* weight, const float* bias, float scaling_factor, float* output, int M, int K) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        sum += input[row * K + i] * weight[i * M + row];
    }
    sum += bias[row];

    float x = sum;
    float swish = x * (1.0f / (1.0f + expf(-x)));
    output[row * K + tid] = swish * scaling_factor;
}

torch::Tensor fused_swish_scale_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    int M = weight.size(0);
    int K = input.size(1);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    int grid_size = M;
    fused_swish_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        M,
        K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_swish_scale_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_swish_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_swish_scale_cuda(x, self.matmul.weight, self.matmul.bias, self.scaling_factor)