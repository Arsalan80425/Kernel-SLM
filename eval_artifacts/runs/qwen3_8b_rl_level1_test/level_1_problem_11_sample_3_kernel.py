import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused einsum operation
source = """
#include <torch/extension.h>

__global__ void einsum_kernel(const float* A, const float* B, float* C, int b, int i, int j, int l, int k) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= b * i * j * k) return;

    // Compute (b, i, j, k) indices
    int b_idx = tid / (i * j * k);
    int rem = tid % (i * j * k);
    int j_idx = rem / (i * k);
    int rem_j = rem % (i * k);
    int i_idx = rem_j / k;
    int k_idx = rem_j % k;

    float sum = 0.0f;
    for (int l_idx = 0; l_idx < l; ++l_idx) {
        sum += A[b_idx * i * j * l + i_idx * j * l + j_idx * l + l_idx] *
               B[l_idx * k + k_idx];
    }
    C[b_idx * i * j * k + i_idx * j * k + j_idx * k + k_idx] = sum;
}

torch::Tensor einsum_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty({A.size(0), A.size(1), A.size(2), B.size(1)}, A.options());
    int b = A.size(0);
    int i = A.size(1);
    int j = A.size(2);
    int l = A.size(3);
    int k = B.size(1);
    int total_threads = b * i * j * k;
    const int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;
    einsum_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), b, i, j, l, k);
    return C;
}
"""

cpp_src = """
torch::Tensor einsum_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
einsum_extension = load_inline(
    name='einsum_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['einsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return einsum_extension.einsum_cuda(A, B)