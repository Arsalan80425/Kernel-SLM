import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused matmul and triu
source = """
#include <torch/extension.h>

__global__ void matmul_triu_kernel(const float* A, const float* B, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int i = idx / N;
    int j = idx % N;

    if (i > j) {
        output[idx] = 0.0f;
    } else {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[i * N + k] * B[k * N + j];
        }
        output[idx] = sum;
    }
}

torch::Tensor matmul_triu_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto output = torch::empty({N, N}, A.options());
    
    int block_size = 256;
    int num_blocks = (N * N + block_size - 1) / block_size;
    
    matmul_triu_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), output.data_ptr<float>(), N);
    
    return output;
}
"""

cpp_src = """
torch::Tensor matmul_triu_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
matmul_triu = load_inline(
    name='matmul_triu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_triu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return matmul_triu.matmul_triu_cuda(A, B)