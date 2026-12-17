import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused triu matmul
source = """
#include <torch/extension.h>

__global__ void triu_matmul_kernel(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        if (k <= i && k <= j) {
            sum += A[i * N + k] * B[k * N + j];
        }
    }
    C[i * N + j] = sum;
}

torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    int num_elements = N * N;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    triu_matmul_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    return C;
}
"""

cpp_src = """
torch::Tensor triu_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
triu_matmul_extension = load_inline(
    name='triu_matmul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triu_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return triu_matmul_extension.triu_matmul_cuda(A, B)