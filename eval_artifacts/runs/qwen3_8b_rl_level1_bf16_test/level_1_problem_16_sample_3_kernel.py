import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for matrix multiplication
source = """
#include <torch/extension.h>

__global__ void transpose_add_kernel(const float* A, float* C, int K, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < K) {
        C[row * M] = A[row * M];
    }
}

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float smem[];
    float* B_shared = smem;
    
    int row = blockIdx.x;
    float acc = 0.0f;
    
    // Load B into shared memory
    for (int b = threadIdx.x; b < K; b += blockDim.x) {
        B_shared[b] = B[b * N];
    }
    __syncthreads();
    
    // Compute matrix multiplication
    for (int b = threadIdx.x; b < K; b += blockDim.x) {
        acc += A[row * K + b] * B_shared[b];
    }
    
    // Write result
    if (threadIdx.x == 0) {
        C[row * N] = acc;
    }
}

torch::Tensor transpose_add_cuda(torch::Tensor A, int K, int M) {
    auto C = torch::empty({K, M}, A.options());
    const int block_size = 256;
    int num_blocks = (K + block_size - 1) / block_size;
    transpose_add_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), C.data_ptr<float>(), K, M);
    return C;
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N) {
    auto C = torch::empty({M, N}, A.options());
    const int block_size = 256;
    const int grid_size = M;
    
    matmul_kernel<<<grid_size, block_size, K * sizeof(float)>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor transpose_add_cuda(torch::Tensor A, int K, int M);
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N);
"""

# Compile and load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['transpose_add_cuda', 'matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        K = A.size(0)
        M = A.size(1)
        N = B.size(1)
        A_T = custom_ops.transpose_add_cuda(A, K, M)
        return custom_ops.matmul_cuda(A_T, B, M, K, N)