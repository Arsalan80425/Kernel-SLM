import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for batched matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_bmm_kernel(const float* A, const float* B, float* C, int batch_size, int m, int k, int n) {
    int batch_idx = blockIdx.x;
    int thread_id = threadIdx.x;
    int total_threads = blockDim.x;

    // Calculate output indices
    int i = thread_id / n;
    int j = thread_id % n;

    if (batch_idx >= batch_size || i >= m || j >= n) return;

    float sum = 0.0f;
    for (int l = 0; l < k; ++l) {
        int A_idx = batch_idx * m * k + i * k + l;
        int B_idx = batch_idx * k * n + l * n + j;
        sum += A[A_idx] * B[B_idx];
    }
    C[batch_idx * m * n + i * n + j] = sum;
}

torch::Tensor fused_bmm_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty({A.size(0), A.size(1), B.size(2)}, A.options());
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    const int block_size = 256;
    int num_blocks = batch_size;

    fused_bmm_kernel<<<num_blocks, block_size>>>(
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