import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix-vector multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.y; i < K; i += blockDim.y) {
        sum += A[row * K + i] * B[i];
    }

    __shared__ float shared_sum[256];
    int lane = threadIdx.y;
    int wid = threadIdx.x;

    shared_sum[lane] = sum;
    __syncthreads();

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (lane < s) {
            sum += shared_sum[lane + s];
        }
        __syncthreads();
        shared_sum[lane] = sum;
        __syncthreads();
    }

    if (lane == 0) {
        C[row] = shared_sum[0];
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    auto C = torch::empty({M, 1}, A.options());

    int block_x = 256;
    int block_y = 16;
    int grid_x = (M + block_x - 1) / block_x;

    matmul_kernel<<<grid_x, dim3(block_x, block_y)>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        K
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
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