import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused diagonal matrix multiplication
source = """
#include <torch/extension.h>

__global__ void diag_mul_kernel(const float* A, const float* B, float* C, int N, int M) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    if (row >= N || tid >= M) return;
    
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += A[i] * B[i * M + tid];
    }
    C[row * M + tid] = sum;
}

torch::Tensor diag_mul_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty({A.size(0), B.size(1)}, B.options());
    int N = A.size(0);
    int M = B.size(1);
    
    const int block_size = 256;
    int grid_size = N;
    
    diag_mul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N,
        M
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor diag_mul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
diag_mul_extension = load_inline(
    name='diag_mul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['diag_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, A, B):
        return diag_mul_extension.diag_mul_cuda(A, B)