import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused transpose and matmul CUDA kernel
source = """
#include <torch/extension.h>

__global__ void transpose_matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float shared_mem[];
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row >= M || col >= N) return;

    int tid = threadIdx.x;
    int k = tid;

    float sum = 0.0f;

    for (int i = 0; i < K; i += blockDim.x) {
        float a = (k + i) < K ? A[(k + i) * M + row] : 0.0f;
        float b = (k + i) < K ? B[col * K + (k + i)] : 0.0f;
        sum += a * b;
    }

    shared_mem[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += shared_mem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[col * M + row] = sum;
    }
}

torch::Tensor transpose_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(1);
    int K = A.size(0);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = M;

    size_t shared_mem_size = block_size * sizeof(float);

    transpose_matmul_kernel<<<grid_size, block_size, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        K,
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor transpose_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['transpose_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_ops.transpose_matmul_cuda(A, B)