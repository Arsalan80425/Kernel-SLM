import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float smem[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = threadIdx.z; k < K; k += blockDim.z) {
        acc += A[row * K + k] * B[k * N + col];
    }
    smem[threadIdx.z] = acc;

    __syncthreads();

    for (int s = blockDim.z / 2; s > 0; s >>= 1) {
        if (threadIdx.z < s) {
            acc += smem[threadIdx.z + s];
        }
        __syncthreads();
        smem[threadIdx.z] = acc;
        __syncthreads();
    }

    if (threadIdx.z == 0) {
        C[row * N + col] = smem[0];
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 16;
    int num_rows = (M + block_size - 1) / block_size;
    int num_cols = (N + block_size - 1) / block_size;

    dim3 grid(num_rows, num_cols);
    dim3 block(block_size, block_size, (K + block_size - 1) / block_size);

    matmul_kernel<<<grid, block, block_size * block_size * sizeof(float)>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul_ext = load_inline(
    name='matmul_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_ext.matmul_cuda(A, B)