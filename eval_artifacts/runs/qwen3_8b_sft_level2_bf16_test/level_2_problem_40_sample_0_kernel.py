import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, scaling, and residual addition
source = """
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(const float* weight, const float* bias, float scaling_factor, const float* x, float* y, int M, int K) {
    int row = blockIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int col = threadIdx.x; col < K; col += blockDim.x) {
        int weight_idx = col * K + row;
        sum += weight[weight_idx] * x[col * K + row];
    }

    sum += bias[row];
    sum *= scaling_factor;
    sum += x[row * K + row];  // Add original input's diagonal element
    y[row * K + row] = sum;
}

torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor weight, torch::Tensor bias, float scaling_factor, torch::Tensor x) {
    int M = x.size(0);
    int K = x.size(1);
    auto y = torch::empty_like(x);

    const int block_size = 256;
    int grid_size = M;
    fused_matmul_scale_add_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        M,
        K
    );

    return y;
}
"""

cpp_src = """
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor weight, torch::Tensor bias, float scaling_factor, torch::Tensor x);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_scale_add_cuda(
            self.matmul.weight,
            self.matmul.bias,
            self.scaling_factor,
            x
        )