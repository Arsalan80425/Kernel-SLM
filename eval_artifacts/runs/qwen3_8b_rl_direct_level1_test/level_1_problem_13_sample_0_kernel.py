import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM kernel for symmetric matrix multiplication
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_symm_gemm_kernel(const float* A, const float* B, float* C, int N) {
    extern __shared__ float shared[];
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row >= N || col >= N) return;

    // Load A's row and B's column into shared memory
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        shared[i * N + row] = A[row * N + i];
        shared[i * N + col] = B[i * N + col];
    }
    __syncthreads();

    // Compute C[row][col] = A_row * B_col
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += shared[i * N + row] * shared[i * N + col];
    }
    C[row * N + col] = sum;
}

torch::Tensor fused_symm_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    int block_size = 256;
    dim3 grid(N);
    dim3 block(block_size);
    size_t shared_mem_size = N * block_size * sizeof(float);
    fused_symm_gemm_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N
    );
    return C;
}
"""

cpp_src = """
torch::Tensor fused_symm_gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_gemm = load_inline(
    name='fused_gemm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_symm_gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_gemm.fused_symm_gemm_cuda(A, B)