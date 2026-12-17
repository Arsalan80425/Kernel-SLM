import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused diagonal matrix multiplication
source = """
#include <torch/extension.h>

__global__ void diag_mult_kernel(const float* A, const float* B, float* C, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    for (int col = 0; col < M; ++col) {
        C[row * M + col] = A[row] * B[row * M + col];
    }
}

torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    int M = B.size(1);
    auto C = torch::empty({N, M}, A.options());

    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    diag_mult_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N, M);

    return C;
}
"""

cpp_src = """
torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
diag_mult = load_inline(
    name='diag_mult',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['diag_mult_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return diag_mult.diag_mult_cuda(A, B)