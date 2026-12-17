import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused batched matrix multiplication
source = """
#include <torch/extension.h>

__global__ void bmm_kernel(const float *A, const float *B, float *C, int batch_size, int m, int k, int n) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int elements_per_thread = (m * n + blockDim.x - 1) / blockDim.x;
    for (int i = tid; i < m * n; i += blockDim.x) {
        int row = i / n;
        int col = i % n;

        float sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            int A_idx = batch_idx * m * k + row * k + j;
            int B_idx = batch_idx * k * n + j * n + col;
            sum += A[A_idx] * B[B_idx];
        }
        C[batch_idx * m * n + row * n + col] = sum;
    }
}

torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    auto C = torch::empty({batch_size, m, n}, A.options());

    int threads_per_block = 256;
    int blocks_per_batch = (m * n + threads_per_block - 1) / threads_per_block;

    bmm_kernel<<<batch_size, threads_per_block>>>(
        A.const_data_ptr<float>(),
        B.const_data_ptr<float>(),
        C.mutable_data_ptr<float>(),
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