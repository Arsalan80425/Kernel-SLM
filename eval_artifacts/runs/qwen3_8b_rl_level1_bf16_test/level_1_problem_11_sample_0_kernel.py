import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused einsum (bijl, lk -> bijk)
source = """
#include <torch/extension.h>

__global__ void einsum_bijk_kernel(const float* A, const float* B, float* output, 
                                   int b, int i, int j, int l, int k) {
    const int group_id = blockIdx.x;
    const int k_idx = threadIdx.x;
    
    if (group_id >= b * i * j || k_idx >= k) return;

    const int b_idx = group_id / (i * j);
    const int remaining = group_id % (i * j);
    const int i_idx = remaining / j;
    const int j_idx = remaining % j;

    const int A_offset = b_idx * i * j * l + i_idx * j * l + j_idx * l + k_idx;
    const int B_offset = k_idx * l;

    float sum = 0.0f;
    for (int m = 0; m < l; ++m) {
        sum += A[A_offset + m] * B[B_offset + m];
    }
    output[A_offset] = sum;
}

torch::Tensor einsum_bijk_cuda(torch::Tensor A, torch::Tensor B) {
    const int b = A.size(0);
    const int i = A.size(1);
    const int j = A.size(2);
    const int l = A.size(3);
    const int k = B.size(1);
    
    auto output = torch::empty({b, i, j, k}, A.options());
    const int num_groups = b * i * j;
    const int block_size = k;
    
    einsum_bijk_kernel<<<num_groups, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        b, i, j, l, k
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor einsum_bijk_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
einsum_extension = load_inline(
    name='einsum_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['einsum_bijk_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return einsum_extension.einsum_bijk_cuda(A, B)