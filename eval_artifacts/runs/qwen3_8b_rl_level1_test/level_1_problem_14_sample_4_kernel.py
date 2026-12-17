import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused matrix multiplication and upper triangular extraction
source = """
#include <torch/extension.h>

__global__ void fused_triu_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    int tid = threadIdx.x;

    float val = 0.0f;

    for (int k = col; k < N; k += blockDim.x) {
        val += A[row * N + k] * B[k * N + col];
    }

    if (col <= N - 1 - tid) {
        C[row * N + col] = val;
    }
}

torch::Tensor fused_triu_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    
    int block_size = 256;
    int grid_size = N;
    
    fused_triu_matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor fused_triu_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_triu = load_inline(
    name='fused_triu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_triu_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_triu.fused_triu_matmul_cuda(A, B)