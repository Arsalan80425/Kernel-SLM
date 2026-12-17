import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused diagonal matrix multiplication
source = """
#include <torch/extension.h>

__global__ void diag_mult_kernel(const float* A, const float* B, float* C, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    for (int j = 0; j < M; ++j) {
        C[row * M + j] = A[row] * B[row * M + j];
    }
}

torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty_like(B);
    int N = A.size(0);
    int M = B.size(1);
    
    const int block_size = 256;
    int num_blocks = (N + block_size - 1) / block_size;
    
    diag_mult_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), 
                                                C.data_ptr<float>(), N, M);
    
    return C;
}
"""

cpp_src = """
torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
diag_mult_extension = load_inline(
    name='diag_mult_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['diag_mult_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, A, B):
        return diag_mult_extension.diag_mult_cuda(A, B)