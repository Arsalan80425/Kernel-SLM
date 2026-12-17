import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for optimized matrix multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float smem[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float* B_col = smem;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        B_col[i] = B[i * N];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += A[row * K + i] * B_col[i];
    }
    C[row * N + blockIdx.y] = sum;
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_rows = (M + block_size - 1) / block_size;
    int grid_cols = N;

    dim3 grid(grid_rows, grid_cols);
    dim3 block(block_size);

    size_t smem_size = K * sizeof(float);
    matmul_kernel<<<grid, block, smem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
custom_matmul = load_inline(
    name='custom_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return custom_matmul.matmul_cuda(A, B)