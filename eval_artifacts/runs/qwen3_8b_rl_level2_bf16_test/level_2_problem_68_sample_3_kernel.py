import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear, min, and subtraction
source = """
#include <torch/extension.h>

__global__ void fused_linear_min_sub_kernel(const float* input, const float* weight, const float* bias, float* output, float constant, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) return;

    int i = idx / K;
    int j = idx % K;

    float val = input[i * K + j];
    val = fminf(val, constant);
    val -= constant;
    output[i * K + j] = val;
}

torch::Tensor fused_linear_min_sub_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty_like(input);
    
    int block_size = 256;
    int grid_size = (M * K + block_size - 1) / block_size;
    
    fused_linear_min_sub_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        constant,
        M,
        K
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_min_sub_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_min_sub_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))

    def forward(self, x):
        return fused_ops.fused_linear_min_sub_cuda(x, self.linear.weight, self.linear.bias, self.constant.item())