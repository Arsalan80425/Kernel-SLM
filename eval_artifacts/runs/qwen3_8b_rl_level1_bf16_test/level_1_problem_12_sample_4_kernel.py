import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused diagonal matrix multiplication
source = """
#include <torch/extension.h>

__global__ void diag_mult_kernel(const float* A, const float* B, float* C, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx / M;
    int j = idx % M;

    if (i < N && j < M) {
        C[idx] = A[i] * B[i * M + j];
    } else {
        C[idx] = 0.0f;
    }
}

torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    int M = B.size(1);
    auto C = torch::empty({N, M}, A.options());
    int total_elements = N * M;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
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
        super(ModelNew, self).__init__()

    def forward(self, A, B):
        return diag_mult.diag_mult_cuda(A, B)