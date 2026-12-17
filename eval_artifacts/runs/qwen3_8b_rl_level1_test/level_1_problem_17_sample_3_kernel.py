import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM CUDA kernel
source = """
#include <torch/extension.h>

__global__ void gemm_kernel(const float* A, const float* B_T, float* C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += A[row * K + i] * B_T[i * N + col];
    }
    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        sum = 0.0f;
        for (int s = 0; s < blockDim.x; s++) {
            sum += shared_sum[s];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B_T, int M, int K, int N) {
    auto C = torch::empty({M, N}, A.options());
    const int block_size = 256;
    const int grid_size = (M + block_size - 1) / block_size;
    gemm_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B_T.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    return C;
}
"""

cpp_src = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B_T, int M, int K, int N);
"""

# Load the CUDA extension
gemm_extension = load_inline(
    name='gemm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        B_T = B.t()
        M = A.size(0)
        K = A.size(1)
        N = B.size(0)
        return gemm_extension.gemm_cuda(A, B_T, M, K, N)