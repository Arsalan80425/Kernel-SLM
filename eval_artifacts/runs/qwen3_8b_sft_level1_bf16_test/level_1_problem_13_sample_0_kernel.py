import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused symmetric matrix multiplication CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_symmatmul_kernel(const float* A, const float* B, float* C, int N) {
    extern __shared__ float smem[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float a = A[row * N + j];
        float b = B[j * N + row];
        sum += a * b;
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.x % WARP_SIZE == 0) {
        smem[threadIdx.x / WARP_SIZE] = sum;
    }
    __syncthreads();

    for (int i = threadIdx.x / WARP_SIZE; i < WARP_SIZE; i += blockDim.x / WARP_SIZE) {
        sum += smem[i];
        sum = warp_reduce_sum(sum);
    }

    if (threadIdx.x == 0) {
        C[row * N + row] = sum;
    }
}

torch::Tensor fused_symmatmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    fused_symmatmul_kernel<<<grid_size, block_size, (block_size / WARP_SIZE) * sizeof(float)>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N
    );
    return C;
}
"""

cpp_src = """
torch::Tensor fused_symmatmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_symmatmul = load_inline(
    name='fused_symmatmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_symmatmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_symmatmul.fused_symmatmul_cuda(A, B)