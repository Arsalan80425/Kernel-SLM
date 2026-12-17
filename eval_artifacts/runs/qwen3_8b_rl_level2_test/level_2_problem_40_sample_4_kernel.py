import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, scale, and residual addition
source = """
#include <torch/extension.h>

__global__ void fused_linear_scale_residual_kernel(const float* weight, const float* bias, const float* input, float scaling_factor, float* output, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int w_idx = idx * K + k;
        sum += input[k] * (weight[w_idx] + bias[idx]);
    }

    float scaled_sum = sum * scaling_factor;
    output[idx] = scaled_sum + sum;
}

torch::Tensor fused_linear_scale_residual_cuda(torch::Tensor weight, torch::Tensor bias, torch::Tensor input, float scaling_factor) {
    int M = bias.size(0);
    int K = input.size(1);
    auto output = torch::empty(M, input.options());

    int total_elements = M;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_linear_scale_residual_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        M,
        K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_scale_residual_cuda(torch::Tensor weight, torch::Tensor bias, torch::Tensor input, float scaling_factor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_scale_residual_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_linear_scale_residual_cuda(
            self.matmul.weight, 
            self.matmul.bias, 
            x, 
            self.scaling_factor
        )