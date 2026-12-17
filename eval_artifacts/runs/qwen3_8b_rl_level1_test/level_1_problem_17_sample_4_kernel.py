import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix multiplication and transpose
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void matmul_transpose_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float shared_B[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Load B's column into shared memory
    if (tid < K) {
        shared_B[tid] = B[tid * N];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < K; i += stride) {
        sum += A[row * K + i] * shared_B[i];
    }
    sum = warp_reduce_sum(sum);

    if (tid == 0) {
        C[row * N] = sum;
    }
}

torch::Tensor matmul_transpose_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    const int block_size = 256;
    matmul_transpose_kernel<<<M, block_size, K * sizeof(float)>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N
    );
    return C;
}
"""

cpp_src = """
torch::Tensor matmul_transpose_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
matmul_transpose = load_inline(
    name='matmul_transpose',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_transpose.matmul_transpose_cuda(A, B.T)