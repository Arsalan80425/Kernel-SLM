import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D tensor-matrix multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* output, int N, int M, int K, int L) {
    int n = blockIdx.x;
    int m = blockIdx.y;
    int l = threadIdx.x;

    if (n >= N || m >= M || l >= L) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[n * M * K + m * K + k] * B[k * L + l];
    }
    output[n * M * L + m * L + l] = sum;
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto output = torch::empty({A.size(0), A.size(1), B.size(1)}, A.options());
    int N = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int L = B.size(1);

    dim3 grid(N, M);
    dim3 block(L);
    matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), output.data_ptr<float>(), N, M, K, L);
    return output;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return custom_ops.matmul_cuda(A, B)