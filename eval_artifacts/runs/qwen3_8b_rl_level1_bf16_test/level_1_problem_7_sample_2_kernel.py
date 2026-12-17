import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the optimized GEMM kernel for small K
source = """
#include <torch/extension.h>

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Input tensors must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0), "Incompatible dimensions");
    
    auto output = torch::empty({A.size(0), B.size(1)}, A.options());
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    
    const int block_size = 256;
    int grid_size = M;
    
    gemm_kernel<<<grid_size, block_size>>>(
        A.const_data_ptr<float>(),
        B.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, K, N
    );
    
    return output;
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
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return gemm_extension.gemm_cuda(A, B)