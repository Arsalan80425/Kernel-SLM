import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM + sigmoid + scaling + addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_sigmoid_scale_add_kernel(
    const float* A,
    const float* B,
    float* C,
    float* original_x,
    float scaling_factor,
    int M,
    int K,
    int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum * scaling_factor;
    C[row * N + col] += original_x[row * N + col];
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor original_x,
    float scaling_factor
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_sigmoid_scale_add_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        original_x.data_ptr<float>(),
        scaling_factor,
        M,
        K,
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor original_x,
    float scaling_factor
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sigmoid_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        A = self.gemm.weight
        B = self.gemm.bias
        C = torch.empty_like(x)
        original_x = x
        return fused_ops.fused_gemm_sigmoid_scale_add_cuda(
            A, B, C, original_x, self.scaling_factor
        )