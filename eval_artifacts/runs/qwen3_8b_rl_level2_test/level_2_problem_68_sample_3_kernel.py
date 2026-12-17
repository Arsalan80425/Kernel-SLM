import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused linear, min, and subtraction
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_linear_min_sub_kernel(const float* input, const float* weight, const float* bias, float constant, float* output, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    // Compute linear output
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += input[row * K + k] * weight[k * N];
    }
    val += bias[row];

    // Apply min and subtract
    val = fminf(val, constant);
    val -= constant;

    output[row] = val;
}

torch::Tensor fused_linear_min_sub_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M}, input.options());
    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_linear_min_sub_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        constant,
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_min_sub_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant);
"""

# Load the CUDA extension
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
        return fused_ops.fused_linear_min_sub_cuda(
            x, self.linear.weight, self.linear.bias, self.constant.item()
        )