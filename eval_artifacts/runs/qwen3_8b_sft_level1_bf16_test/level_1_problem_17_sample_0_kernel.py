import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for fused matmul
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <cublasLt_reduce.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;

    for (int k = threadIdx.z; k < K; k += blockDim.z) {
        sum += A[row * K + k] * B[k * N + col];
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.z == 0 && threadIdx.y == 0 && threadIdx.x == 0) {
        C[row * N + col] = sum;
    }
}

torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    dim3 block(16, 16, 32);
    dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    fused_matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), output.data_ptr<float>(), M, K, N);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_matmul = load_inline(
    name='fused_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_matmul.fused_matmul_cuda(A, B)