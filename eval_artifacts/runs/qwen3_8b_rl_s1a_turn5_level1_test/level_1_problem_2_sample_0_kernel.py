import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized fused matrix multiplication kernel with 2D grid/block and shared memory
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float smem[];
    float* shared_A = smem;
    float* shared_B = smem + (K + 31)/32 * sizeof(float);

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    int tile_size = 32;
    int A_rows = (K + tile_size - 1) / tile_size;
    int B_cols = (N + tile_size - 1) / tile_size;

    // Load A tile
    for (int a = 0; a < A_rows; ++a) {
        int A_idx = row * K + a * tile_size + threadIdx.x;
        shared_A[A_idx] = (A_idx < K) ? A[A_idx] : 0.0f;
    }
    __syncthreads();

    // Load B tile
    for (int b = 0; b < B_cols; ++b) {
        int B_idx = b * tile_size + threadIdx.x;
        shared_B[B_idx] = (B_idx < N) ? B[a * N + col] : 0.0f;
    }
    __syncthreads();

    // Warp-level matrix multiplication
    float sum = 0.0f;
    for (int a = 0; a < A_rows; ++a) {
        float A_val = shared_A[a * tile_size + threadIdx.x];
        float B_val = shared_B[threadIdx.x];
        sum += A_val * B_val;
    }

    // Warp reduction
    sum = warp_reduce_sum(sum);

    // Write result
    if (threadIdx.x == 0) {
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    int tile_size = 32;
    int A_rows = (K + tile_size - 1) / tile_size;
    int B_cols = (N + tile_size - 1) / tile_size;

    dim3 block(tile_size, tile_size);
    dim3 grid((M + tile_size - 1) / tile_size, (N + tile_size - 1) / tile_size);

    size_t shared_mem_size = (A_rows * tile_size + B_cols * tile_size) * sizeof(float);
    matmul_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the optimized CUDA extension
matmul_extension = load_inline(
    name='matmul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_extension.matmul_cuda(A, B)