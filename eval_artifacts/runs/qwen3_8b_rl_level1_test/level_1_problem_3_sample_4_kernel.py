import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused batched matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_bmm_kernel(const float *A, const float *B, float *C, int batch_size, int M, int K, int N) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    int stride = blockDim.x;

    float sum = 0.0f;

    for (int i = tid; i < K; i += stride) {
        float a_val = A[batch_idx * M * K + i * M];
        for (int j = tid; j < N; j += stride) {
            float b_val = B[batch_idx * K * N + i * N + j];
            sum += a_val * b_val;
        }
    }

    C[batch_idx * M * N + tid * N] = sum;
}

torch::Tensor fused_bmm_cuda(torch::Tensor A, torch::Tensor B) {
    int batch_size = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int N = B.size(2);

    auto C = torch::empty({batch_size, M, N}, A.options());

    int block_size = 256;
    int num_blocks = batch_size;

    fused_bmm_kernel<<<num_blocks, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        batch_size,
        M,
        K,
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_bmm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
fused_bmm = load_inline(
    name='fused_bmm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bmm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_bmm.fused_bmm_cuda(A, B)