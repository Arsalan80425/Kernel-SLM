import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for matrix-vector multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K) {
    extern __shared__ float sdata[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.y; i < K; i += blockDim.y) {
        sum += A[row * K + i] * B[i];
    }

    sdata[threadIdx.y] = sum;
    __syncthreads();

    for (int offset = blockDim.y / 2; offset > 0; offset >>= 1) {
        if (threadIdx.y < offset) {
            sdata[threadIdx.y] += sdata[threadIdx.y + offset];
        }
        __syncthreads();
    }

    if (threadIdx.y == 0) {
        C[row] = sdata[0];
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    auto C = torch::empty({M, 1}, A.options());

    int block_size = 256;
    int threads_per_block = block_size;
    int blocks = (M + threads_per_block - 1) / threads_per_block;

    dim3 grid(blocks);
    dim3 block(threads_per_block, 1);

    size_t shared_mem = (block_size + 1) * sizeof(float);
    matmul_kernel<<<grid, block, shared_mem>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        C.data_ptr<float>(),
        M, K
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