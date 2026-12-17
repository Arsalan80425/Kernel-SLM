import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused batched matrix multiplication
source = """
#include <torch/extension.h>

__global__ void bmm_kernel(const float* A, const float* B, float* C, int batch_size, int M, int K, int N) {
    int batch = blockIdx.x;
    int i = threadIdx.x;
    int j = threadIdx.y;

    if (batch >= batch_size || i >= M || j >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[batch * M * K + i * K + k] * B[batch * K * N + k * N + j];
    }
    C[batch * M * N + i * N + j] = sum;
}

torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int N = B.size(2);

    auto C = torch::empty({batch_size, M, N}, A.options());

    dim3 block(16, 16);
    dim3 grid(batch_size);

    bmm_kernel<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        batch_size, M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
bmm_ext = load_inline(
    name='bmm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['bmm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return bmm_ext.bmm_cuda(A, B)