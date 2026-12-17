import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
    }
    return val;
}

__global__ void fused_tril_matmul_kernel(const float* A, const float* B, float* C, int N, int stride_A, int stride_B, int stride_C) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / N;
    int col = tid % N;

    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += A[i * stride_A + row] * B[i * stride_B + col];
    }

    float warp_sum = warp_reduce_sum(sum);
    __shared__ float shm[32];

    if (threadIdx.x % WARP_SIZE == 0) {
        shm[threadIdx.x / WARP_SIZE] = warp_sum;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        if (threadIdx.x == 0) {
            sum = warp_reduce_sum(shm[0]);
        } else {
            sum = 0.0f;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        C[row * stride_C + col] = sum;
    }
}

torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    int block_size = 256;
    int grid_size = (N * N + block_size - 1) / block_size;
    fused_tril_matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N,
        A.stride(0),
        B.stride(0),
        C.stride(0)
    );
    return C;
}
"""

cpp_src = """
torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_tril_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_ops.fused_tril_matmul_cuda(A, B)