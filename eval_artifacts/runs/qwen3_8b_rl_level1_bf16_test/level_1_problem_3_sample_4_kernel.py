import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for batched matrix multiplication (bmm)
source = """
#include <torch/extension.h>

__global__ void bmm_kernel(const float *A, const float *B, float *C, int batch_size, int m, int k, int n) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int i = threadIdx.x;
    int j = threadIdx.y;

    float sum = 0.0f;

    for (int l = 0; l < k; ++l) {
        int A_idx = batch_idx * m * k + i * k + l;
        int B_idx = batch_idx * k * n + l * n + j;
        sum += A[A_idx] * B[B_idx];
    }

    int C_idx = batch_idx * m * n + i * n + j;
    C[C_idx] = sum;
}

torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    auto output = torch::empty({batch_size, m, n}, A.options());

    dim3 block(32, 32);
    dim3 grid(batch_size);

    bmm_kernel<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, m, k, n
    );

    return output;
}
"""

cpp_src = """
torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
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