import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM kernel for symmetric matrix multiplication
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_symm_gemm_kernel(const float* A, const float* B, float* C, int N) {
    extern __shared__ float shared[];
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row >= N || col >= N) return;

    float sum = 0.0f;

    for (int k = threadIdx.y; k < N; k += blockDim.y) {
        float a = A[row * N + k];
        float b = B[k * N + col];
        sum += a * b;
    }

    shared[threadIdx.y * blockDim.x + threadIdx.x] = sum;

    __syncthreads();

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s) {
            sum += shared[threadIdx.y * blockDim.x + threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.y == 0) {
        shared[threadIdx.x] = sum;
    }
    __syncthreads();

    if (threadIdx.y == 0) {
        C[row * N + col] = shared[threadIdx.x];
    }
}

torch::Tensor fused_symm_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);

    int block_size = 256;
    int grid_size = N;
    int num_warps = block_size / WARP_SIZE;

    dim3 block(block_size, 1);
    dim3 grid(grid_size);

    fused_symm_gemm_kernel<<<grid, block, num_warps * sizeof(float)>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_symm_gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_gemm = load_inline(
    name='fused_gemm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_symm_gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_gemm.fused_symm_gemm_cuda(A, B)