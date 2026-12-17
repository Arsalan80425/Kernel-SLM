import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + min + subtract
source = """
#include <torch/extension.h>

__global__ void fused_linear_min_subtract_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float constant,
    float* output,
    int M,
    int K,
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    const int row = idx / N;
    const int col = idx % N;

    // Load input row (K elements)
    float val = input[row * K];
    
    // Compute linear output
    float linear_out = val * weight[col * K] + bias[col];
    
    // Apply min and subtract
    output[idx] = fminf(linear_out, constant) - constant;
}

torch::Tensor fused_linear_min_subtract_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float constant
) {
    auto output = torch::empty_like(input);
    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);
    
    const int block_size = 256;
    const int num_blocks = (M * N + block_size - 1) / block_size;
    
    fused_linear_min_subtract_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        constant,
        output.mutable_data_ptr<float>(),
        M, K, N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_min_subtract_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_min_subtract_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))

    def forward(self, x):
        return fused_ops.fused_linear_min_subtract_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.constant.item()
        )