import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for einsum "bijl,lk->bijk"
source = """
#include <torch/extension.h>

__global__ void einsum_kernel(const float* A, const float* B, float* output, int B, int I, int J, int L, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * I * J * K;
    if (idx >= total_elements) return;

    int b = idx / (I * J * K);
    int remainder = idx % (I * J * K);
    int i = remainder / (J * K);
    remainder %= (J * K);
    int j = remainder / K;
    int k = remainder % K;

    float sum = 0.0f;
    for (int l = 0; l < L; ++l) {
        int A_idx = b * I * J * L + i * J * L + j * L + l;
        int B_idx = l * K + k;
        sum += A[A_idx] * B[B_idx];
    }
    output[idx] = sum;
}

torch::Tensor einsum_cuda(torch::Tensor A, torch::Tensor B) {
    auto output = torch::empty({A.size(0), A.size(1), A.size(2), B.size(1)}, A.options());
    int B_dim = A.size(0);
    int I_dim = A.size(1);
    int J_dim = A.size(2);
    int L_dim = A.size(3);
    int K_dim = B.size(1);

    int total_elements = B_dim * I_dim * J_dim * K_dim;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    einsum_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        B_dim, I_dim, J_dim, L_dim, K_dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor einsum_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
einsum_ext = load_inline(
    name='einsum_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['einsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return einsum_ext.einsum_cuda(A, B)