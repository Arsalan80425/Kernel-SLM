import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_min_bias_kernel(const float* input, const float* bias, float* output, int N, int C) {
    int n = blockIdx.x;
    int c = threadIdx.x;
    if (n >= N || c >= C) return;

    float min_val = INFINITY;
    for (int i = c; i < C; i += blockDim.x) {
        min_val = fminf(min_val, input[n * C + i]);
    }

    output[n * C + c] = min_val + bias[c];
}

torch::Tensor fused_min_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    const int block_size = 256;
    int grid_size = N;
    
    fused_min_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.gemm(x)
        x = self.group_norm(x)
        x = fused_ops.fused_min_bias_cuda(x, self.bias)
        return x