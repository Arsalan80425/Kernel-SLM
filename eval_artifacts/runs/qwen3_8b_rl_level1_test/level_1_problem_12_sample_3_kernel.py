import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused diag(A) @ B
source = """
#include <torch/extension.h>

__global__ void diag_mult_kernel(const float* A, const float* B, float* output, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * M) {
        int i = idx / M;
        int j = idx % M;
        output[idx] = A[i] * B[i * M + j];
    }
}

torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    int M = B.size(1);
    auto output = torch::empty({N, M}, A.options());
    
    int num_elements = N * M;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    diag_mult_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        M
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor diag_mult_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
diag_mult_extension = load_inline(
    name='diag_mult_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['diag_mult_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return diag_mult_extension.diag_mult_cuda(A, B)