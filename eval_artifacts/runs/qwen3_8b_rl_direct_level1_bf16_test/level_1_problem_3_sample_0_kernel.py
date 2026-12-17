import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for batched matrix multiplication
source = """
#include <torch/extension.h>

__global__ void bmm_kernel(const float* A, const float* B, float* C, int batch_size, int m, int k, int n) {
    int batch_idx = blockIdx.x;
    int row_idx = threadIdx.x;
    int col_idx = threadIdx.y;

    if (batch_idx >= batch_size || row_idx >= m || col_idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        int A_idx = batch_idx * m * k + row_idx * k + i;
        int B_idx = batch_idx * k * n + i * n + col_idx;
        sum += A[A_idx] * B[B_idx];
    }
    C[batch_idx * m * n + row_idx * n + col_idx] = sum;
}

torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    auto C = torch::empty({batch_size, m, n}, A.options());

    dim3 grid(batch_size);
    dim3 block(m, n);

    bmm_kernel<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        batch_size,
        m,
        k,
        n
    );

    return C;
}
"""

cpp_src = """
torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
bmm_extension = load_inline(
    name='bmm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['bmm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return bmm_extension.bmm_cuda(A, B)