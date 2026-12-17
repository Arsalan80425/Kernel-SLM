import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused transpose and matmul
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_transpose_matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float shared[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float partial_sum = 0.0f;

    // Load A's column elements into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        shared[i] = A[i * M + row];
    }
    __syncthreads();

    // Warp-level reduction
    for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            shared[threadIdx.x] += shared[threadIdx.x + offset];
        }
        __syncthreads();
    }

    // Block-wide reduction
    if (threadIdx.x == 0) {
        for (int i = 1; i < blockDim.x; i *= 2) {
            partial_sum += shared[i];
        }
    }
    __syncthreads();

    // Compute row sum for C[row]
    if (threadIdx.x == 0) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            partial_sum += shared[i];
        }
    }

    // Compute final C[row][:]
    float row_sum = partial_sum;
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        C[row * N + col] = row_sum * B[col * K + row];
    }
}

torch::Tensor fused_transpose_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(1);
    int K = A.size(0);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_transpose_matmul_kernel<<<grid_size, block_size, K * sizeof(float)>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_transpose_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_transpose_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_transpose_matmul_cuda(A, B)