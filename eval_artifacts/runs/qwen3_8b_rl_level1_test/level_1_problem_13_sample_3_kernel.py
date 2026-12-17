import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused symmetric matrix multiplication
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void sym_gemm_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= N) return;

    float sum = 0.0f;

    for (int k = 0; k < N; k += WARP_SIZE) {
        int warp_k = k / WARP_SIZE;
        int lane_k = k % WARP_SIZE;

        float a = (lane_k + warp_k * WARP_SIZE) < N ? A[row * N + (k + lane_k)] : 0.0f;
        float b = (lane_k + warp_k * WARP_SIZE) < N ? B[(k + lane_k) * N + col] : 0.0f;
        sum += a * b;
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.x % WARP_SIZE == 0) {
        C[row * N + col] = sum;
    }
}

torch::Tensor sym_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    torch::Tensor C = torch::empty({N, N}, A.options());

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    sym_gemm_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    return C;
}
"""

cpp_src = """
torch::Tensor sym_gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
sym_gemm = load_inline(
    name='sym_gemm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sym_gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return sym_gemm.sym_gemm_cuda(A, B)