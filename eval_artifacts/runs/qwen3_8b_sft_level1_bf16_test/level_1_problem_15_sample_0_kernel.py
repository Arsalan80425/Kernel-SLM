import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused tril matmul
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

__global__ void fused_tril_matmul_kernel(const float* A, const float* B, float* C, int N) {
    extern __shared__ float smem[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || j >= N) return;

    int tid = threadIdx.x;
    float sum = 0.0f;

    if (i >= j) {
        int k_start = j;
        int k_end = i;
        int k_stride = blockDim.x;

        for (int k = k_start; k <= k_end; k += k_stride) {
            if (k < N) {
                float a = A[i * N + k];
                float b = B[k * N + j];
                sum += a * b;
            }
        }

        sum = warp_reduce_sum(sum);
        if (tid == 0) {
            smem[j] = sum;
        }
        __syncthreads();

        if (tid == 0) {
            C[i * N + j] = smem[j];
        }
    }
}

torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    int block_size = 32;
    dim3 grid(N, N);
    dim3 block(block_size, block_size);
    size_t shared_mem = block_size * sizeof(float);
    fused_tril_matmul_kernel<<<grid, block, shared_mem>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N
    );
    return C;
}
"""

cpp_src = """
torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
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