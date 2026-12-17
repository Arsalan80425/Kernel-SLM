import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused einsum operation
source = """
#include <torch/extension.h>

__global__ void einsum_kernel(const float* A, const float* B, float* output, 
                             int b, int i, int j, int l, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b * i * j * k) return;

    // Calculate output indices
    int b_idx = idx / (i * j * k);
    int rem = idx % (i * j * k);
    int i_idx = rem / (j * k);
    rem %= (j * k);
    int j_idx = rem / k;
    int k_idx = rem % k;

    // Compute sum over l
    float sum = 0.0f;
    for (int l_idx = 0; l_idx < l; ++l_idx) {
        int A_idx = b_idx * (i * j * l) + i_idx * (j * l) + j_idx * l + l_idx;
        int B_idx = l_idx * k + k_idx;
        sum += A[A_idx] * B[B_idx];
    }

    output[idx] = sum;
}

torch::Tensor einsum_cuda(torch::Tensor A, torch::Tensor B) {
    int b = A.size(0);
    int i = A.size(1);
    int j = A.size(2);
    int l = A.size(3);
    int k = B.size(1);

    auto output = torch::empty({b, i, j, k}, A.options());

    int total_elements = b * i * j * k;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    einsum_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        b, i, j, l, k
    );

    return output;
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