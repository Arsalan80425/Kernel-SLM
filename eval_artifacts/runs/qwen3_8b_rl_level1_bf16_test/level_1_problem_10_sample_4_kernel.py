import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matmul kernel
source = """
#include <torch/extension.h>

__global__ void matmul3d_kernel(const float* A, const float* B, float* output, int N, int M, int K, int L) {
    int block_idx = blockIdx.x;
    int n = block_idx / M;
    int m = block_idx % M;
    int tid = threadIdx.x;

    float sum = 0.0f;

    for (int k = tid; k < K; k += blockDim.x) {
        sum += A[n * M * K + m * K + k] * B[k * L + tid];
    }

    output[block_idx * L + tid] = sum;
}

torch::Tensor matmul3d_cuda(torch::Tensor A, torch::Tensor B) {
    auto output = torch::empty({A.size(0), A.size(1), B.size(1)}, A.options());
    int N = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int L = B.size(1);

    dim3 grid(N * M);
    dim3 block(256);

    matmul3d_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), output.data_ptr<float>(), N, M, K, L);
    return output;
}
"""

cpp_src = """
torch::Tensor matmul3d_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul3d = load_inline(
    name='matmul3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A, B):
        return matmul3d.matmul3d_cuda(A, B)