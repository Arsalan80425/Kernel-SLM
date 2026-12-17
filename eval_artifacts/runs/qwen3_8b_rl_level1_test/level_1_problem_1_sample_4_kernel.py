import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused matrix multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int block_col = blockIdx.x;
    int block_row = blockIdx.y;

    int tile_size = 32;
    extern __shared__ float smem[];

    float* A_tile = smem;
    float* B_tile = smem + tile_size * tile_size;

    // Load A tile
    int a_idx = block_row * N + threadIdx.x;
    if (a_idx < K) {
        A_tile[threadIdx.x] = A[a_idx];
    } else {
        A_tile[threadIdx.x] = 0.0f;
    }

    // Load B tile
    int b_idx = threadIdx.y * N + block_col;
    if (b_idx < K) {
        B_tile[threadIdx.y * N + threadIdx.x] = B[b_idx];
    } else {
        B_tile[threadIdx.y * N + threadIdx.x] = 0.0f;
    }

    __syncthreads();

    // Compute partial sum
    float sum = 0.0f;
    for (int i = 0; i < tile_size; ++i) {
        sum += A_tile[i] * B_tile[i * N];
    }

    // Write result
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        C[block_row * N + block_col] = sum;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());

    int tile_size = 32;
    dim3 block(tile_size, tile_size);
    dim3 grid(M, N);

    size_t shared_mem_size = 2 * tile_size * tile_size * sizeof(float);
    matmul_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_ops.matmul_cuda(A, B)