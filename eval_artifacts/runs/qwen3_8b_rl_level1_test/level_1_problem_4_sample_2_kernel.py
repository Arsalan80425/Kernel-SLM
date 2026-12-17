import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matrix-vector multiplication CUDA kernel
source = """
#include <torch/extension.h>

__global__ void matvec_kernel(const float* A, const float* B, float* C, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[idx * K + k] * B[k];
        }
        C[idx] = sum;
    }
}

torch::Tensor matvec_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    auto C = torch::empty({M, 1}, A.options());
    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    matvec_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K);
    return C;
}
"""

cpp_src = """
torch::Tensor matvec_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matvec_ext = load_inline(
    name='matvec_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matvec_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matvec_ext.matvec_cuda(A, B)