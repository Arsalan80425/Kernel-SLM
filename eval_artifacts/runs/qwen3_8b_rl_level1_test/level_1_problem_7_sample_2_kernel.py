import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM CUDA kernel
source = """
#include <torch/extension.h>

__global__ void gemm_kernel(float *C, const float *A, const float *B, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += A[row * K + i] * B[i * N + threadIdx.y];
    }
    C[row * N + threadIdx.y] = sum;
}

__global__ void gemm_kernel_2D(float *C, const float *A, const float *B, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    for (int col = threadIdx.y; col < N; col += blockDim.y) {
        float sum = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            sum += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    if (K <= 1024) {
        dim3 block(1, K);
        gemm_kernel_2D<<<grid_size, block>>>(C.data_ptr<float>(), A.data_ptr<float>(), B.data_ptr<float>(), M, K, N);
    } else {
        gemm_kernel<<<grid_size, block>>>(C.data_ptr<float>(), A.data_ptr<float>(), B.data_ptr<float>(), M, K, N);
    }

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B);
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
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return gemm_extension.gemm_cuda(A, B)