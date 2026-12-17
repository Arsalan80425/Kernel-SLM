import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused triu matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_triu_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[i * N + k] * B[k * N + j];
    }

    C[idx] = (i <= j) ? sum : 0.0f;
}

torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty({N, N}, A.options());
    
    int num_elements = N * N;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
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
torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
triu_matmul_cuda = load_inline(
    name='triu_matmul_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triu_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return triu_matmul_cuda.triu_matmul_cuda(A, B)