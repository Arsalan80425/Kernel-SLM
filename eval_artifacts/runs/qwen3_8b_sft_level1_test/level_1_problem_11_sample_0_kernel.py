import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 4D tensor-matrix multiplication
source = """
#include <torch/extension.h>

__global__ void einsum_kernel(const float* A, const float* B, float* C, int b, int i, int j, int l, int k) {
    int block_idx = blockIdx.x;
    int b_val = block_idx / j;
    int j_val = block_idx % j;

    int i_val = threadIdx.x;

    if (b_val >= b || j_val >= j || i_val >= i) {
        return;
    }

    int idx = b_val * i * j * k + i_val * j * k + j_val * k;
    float sum = 0.0f;

    __shared__ float shared_sum[256];  // Assuming l <= 256

    for (int l_val = 0; l_val < l; ++l_val) {
        int A_idx = b_val * i * j * l + i_val * j * l + j_val * l + l_val;
        float val = A[A_idx] * B[l_val * k];
        sum += val;
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (threadIdx.x == 0) {
        shared_sum[j_val] = sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        C[idx] = shared_sum[j_val];
    }
}

torch::Tensor einsum_cuda(torch::Tensor A, torch::Tensor B) {
    auto sizes = A.sizes();
    int b = sizes[0], i = sizes[1], j = sizes[2], l = sizes[3];
    auto C = torch::empty({b, i, j, B.size(1)}, A.options());

    int block_size = i;
    int grid_size = b * j;

    einsum_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        b, i, j, l, B.size(0)
    );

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