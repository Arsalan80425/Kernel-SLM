import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused batched GEMM (BMM)
source = """
#include <torch/extension.h>

__global__ void fused_gemm_kernel(const float* A, const float* B, float* C, int batch_size, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * M * N;
    if (idx >= total_elements) return;

    // Calculate batch, M, N indices
    int b = idx / (M * N);
    int remainder = idx % (M * N);
    int m = remainder / N;
    int n = remainder % N;

    // Compute C[b][m][n] = sum_{k=0..K-1} A[b][m][k] * B[b][k][n]
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[b * M * K + m * K + k] * B[b * K * N + k * N + n];
    }
    C[b * M * N + m * N + n] = sum;
}

torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int N = B.size(2);
    
    auto output = torch::empty({batch_size, M, N}, A.options());
    int total_elements = batch_size * M * N;
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_gemm_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        M,
        K,
        N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_gemm = load_inline(
    name='fused_gemm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_gemm.fused_gemm_cuda(A, B)