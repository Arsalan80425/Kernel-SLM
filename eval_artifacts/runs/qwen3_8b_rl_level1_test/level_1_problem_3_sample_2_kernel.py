import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused batched matrix multiplication CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_bmm_kernel(const float* A, const float* B, float* C, int batch_size, int m, int k, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * m * n;
    if (idx >= total_elements) return;

    // Calculate batch, i, j indices
    int batch = idx / (m * n);
    int remainder = idx % (m * n);
    int i = remainder / n;
    int j = remainder % n;

    float sum = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        int A_idx = batch * m * k + i * k + kk;
        int B_idx = batch * k * n + kk * n + j;
        sum += A[A_idx] * B[B_idx];
    }
    C[idx] = sum;
}

torch::Tensor fused_bmm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    auto output = torch::empty({batch_size, m, n}, A.options());
    int total_elements = batch_size * m * n;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_bmm_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        m,
        k,
        n
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_bmm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_bmm = load_inline(
    name='fused_bmm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bmm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_bmm.fused_bmm_cuda(A, B)