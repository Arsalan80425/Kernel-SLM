import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix multiplication and tril
source = """
#include <torch/extension.h>

__global__ void fused_tril_matmul_kernel(const float* A, const float* B, float* C, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * M) return;

    int i = idx / M;
    int j = idx % M;

    float sum = 0.0f;
    for (int k = 0; k < M; ++k) {
        if (k <= i && k <= j) {
            sum += A[i * M + k] * B[k * M + j];
        }
    }

    C[idx] = (j <= i) ? sum : 0.0f;
}

torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    auto C = torch::empty({M, M}, A.options());

    int total_elements = M * M;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_tril_matmul_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M);
    return C;
}
"""

cpp_src = """
torch::Tensor fused_tril_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_tril_matmul_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_ops.fused_tril_matmul_cuda(A, B)