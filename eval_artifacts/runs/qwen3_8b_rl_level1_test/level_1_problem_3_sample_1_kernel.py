import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused batched matrix multiplication
source = """
#include <torch/extension.h>

__global__ void bmm_kernel(const float *A, const float *B, float *C, 
                          int batch_size, int m, int k, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * m * n;
    if (idx >= total_elements) return;

    int b = idx / (m * n);
    int remainder = idx % (m * n);
    int i = remainder / n;
    int j = remainder % n;

    float sum = 0.0f;
    for (int l = 0; l < k; ++l) {
        int A_idx = b * m * k + i * k + l;
        int B_idx = b * k * n + l * n + j;
        sum += A[A_idx] * B[B_idx];
    }
    C[idx] = sum;
}

torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    auto C = torch::empty({batch_size, m, n}, A.options());
    int total_elements = batch_size * m * n;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    bmm_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        batch_size, m, k, n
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