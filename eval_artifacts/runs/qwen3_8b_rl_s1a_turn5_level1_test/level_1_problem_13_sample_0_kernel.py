import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM kernel for symmetric matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_gemm_kernel(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * N) {
        int i = idx / N;
        int j = idx % N;
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[i * N + k] * B[k * N + j];
        }
        C[idx] = sum;
    }
}

torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty_like(A);
    int N = A.size(0);
    int block_size = 256;
    int num_blocks = (N * N + block_size - 1) / block_size;
    fused_gemm_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    return C;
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

    def forward(self, A, B):
        return fused_gemm.fused_gemm_cuda(A, B)