import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused diagonal matrix multiplication
source = """
#include <torch/extension.h>

__global__ void diag_mult_kernel(const float* A, const float* B, float* output, int N, int M) {
    int i = blockIdx.x;
    int j = threadIdx.x;
    if (i < N && j < M) {
        output[i * M + j] = A[i] * B[i * M + j];
    }
}

torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 1, "A must be 1D");
    TORCH_CHECK(B.dim() == 2, "B must be 2D");
    TORCH_CHECK(A.size(0) == B.size(0), "A and B must have matching N dimensions");
    int N = A.size(0);
    int M = B.size(1);
    auto output = torch::empty({N, M}, A.options());
    const int block_size = M;
    const int grid_size = N;
    diag_mult_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), output.data_ptr<float>(), N, M);
    return output;
}
"""

cpp_src = """
torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
diag_mult_extension = load_inline(
    name='diag_mult_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['diag_mult_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return diag_mult_extension.diag_mult_cuda(A, B)