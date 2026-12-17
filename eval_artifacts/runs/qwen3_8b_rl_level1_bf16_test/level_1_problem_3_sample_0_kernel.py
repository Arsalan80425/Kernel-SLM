import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for batched matrix multiplication
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void batched_gemm_kernel(const float *A, const float *B, float *C, int m, int k, int n, int batch_size) {
    int batch = blockIdx.x;
    int row = blockIdx.y * blockDim.x + threadIdx.x;
    int col = blockIdx.z * blockDim.y + threadIdx.y;

    if (batch >= batch_size || row >= m || col >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += A[batch * m * k + row * k + i] * B[batch * k * n + i * n + col];
    }
    C[batch * m * n + row * n + col] = sum;
}

torch::Tensor batched_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    auto C = torch::empty({batch_size, m, n}, A.options());

    dim3 grid(batch_size, (m + 31) / 32, (n + 31) / 32);
    dim3 block(32, 32);

    batched_gemm_kernel<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        m, k, n,
        batch_size
    );

    return C;
}
"""

cpp_src = """
torch::Tensor batched_gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['batched_gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return custom_ops.batched_gemm_cuda(A, B)