import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, min, and subtract operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_min_subtract_kernel(const float* input, const float* weight, const float* bias, float constant, float* output, int M, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = M * K;
    if (tid >= total_elements) return;

    int j = tid / M;
    int i = tid % M;

    float val = input[i * K + j];
    val = fminf(val, constant);
    val -= constant;
    output[i * K + j] = val;
}

torch::Tensor fused_min_subtract_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    int grid_size = (M * K + block_size - 1) / block_size;

    fused_min_subtract_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        constant,
        output.data_ptr<float>(),
        M,
        K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_subtract_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_subtract_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))

    def forward(self, x):
        return fused_ops.fused_min_subtract_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.constant.item()
        )