import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused matmul, scaling, and addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(const float* A, const float* B, float* C, const float* original_C, float scaling_factor, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[i * K + k] * B[k * N + j];
    }

    float scaled = sum * scaling_factor;
    C[idx] = scaled + original_C[idx];
}

torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor original_C, float scaling_factor) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    int total_elements = M * N;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_matmul_scale_add_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        original_C.data_ptr<float>(),
        scaling_factor,
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor original_C, float scaling_factor);
"""

# Load the CUDA extension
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
        A = self.matmul.weight
        B = self.matmul.bias
        original_C = x  # Preserve original input for residual
        return fused_ops.fused_matmul_scale_add_cuda(A, B, original_C, self.scaling_factor)