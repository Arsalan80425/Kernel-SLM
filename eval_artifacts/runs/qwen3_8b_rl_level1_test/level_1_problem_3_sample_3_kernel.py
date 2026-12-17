import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused batched matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_bmm_kernel(const float *A, const float *B, float *C, int batch_size, int m, int k, int n) {
    int batch = blockIdx.x;
    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    int total_elements = m * n;

    for (int idx = tid; idx < total_elements; idx += num_threads) {
        int row = idx / n;
        int col = idx % n;

        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[batch * m * k + row * k + i] * B[batch * k * n + i * n + col];
        }
        C[batch * m * n + row * n + col] = sum;
    }
}

torch::Tensor fused_bmm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    auto C = torch::empty({batch_size, m, n}, A.options());

    const int block_size = 256;
    fused_bmm_kernel<<<batch_size, block_size>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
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
fused_bmm_extension = load_inline(
    name='fused_bmm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bmm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_bmm_extension.fused_bmm_cuda(A, B)