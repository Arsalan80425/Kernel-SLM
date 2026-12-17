import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM kernel for C = A * B^T
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    float* sA = sdata;
    int lda = K;
    int offset = row * lda;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sA[i * lda + threadIdx.x] = A[offset + i];
    }
    __syncthreads();

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < K; j += blockDim.x) {
            sum += sA[i * lda + j] * B[j * N + threadIdx.x];
        }
        sA[i * lda + threadIdx.x] = sum;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        C[row * N + i] = sA[i * lda + threadIdx.x];
    }
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = K * block_size * sizeof(float);

    gemm_kernel<<<grid_size, block_size, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
gemm_extension = load_inline(
    name='gemm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return gemm_extension.gemm_cuda(A, B)