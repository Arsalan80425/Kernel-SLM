import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for matrix multiplication with grid-stride loops and warp reduction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    int stride = blockDim.x * blockDim.y * gridDim.x * gridDim.y;

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sum += A[row * K + k] * B[k * N + col];
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        sdata[0] = sum;
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        C[row * N + col] = sdata[0];
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 16;
    dim3 grid(M, N);
    dim3 block(block_size, block_size);

    size_t shared_mem_size = block_size * block_size * sizeof(float);
    matmul_kernel<<<grid, block, shared_mem_size>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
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