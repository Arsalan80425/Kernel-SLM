import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused einsum operation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void einsum_kernel(const float* A, const float* B, float* output, int b, int i, int j, int l, int k) {
    int b_idx = blockIdx.x;
    int i_idx = blockIdx.y;
    int j_idx = blockIdx.z;
    int l_idx = threadIdx.x;
    if (b_idx >= b || i_idx >= i || j_idx >= j || l_idx >= l) return;

    float sum = 0.0f;
    for (int tid = l_idx; tid < l; tid += blockDim.x) {
        sum += A[b_idx * i * j * l + i_idx * j * l + j_idx * l + tid] * B[tid * k];
    }

    __shared__ float shared_sum[256];
    shared_sum[l_idx] = sum;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (l_idx < s) shared_sum[l_idx] += shared_sum[l_idx + s];
        __syncthreads();
    }

    if (l_idx == 0) {
        output[b_idx * i * j * k + i_idx * j * k + j_idx * k + threadIdx.y] = shared_sum[0];
    }
}

torch::Tensor einsum_cuda(torch::Tensor A, torch::Tensor B) {
    int b = A.size(0);
    int i = A.size(1);
    int j = A.size(2);
    int l = A.size(3);
    int k = B.size(1);

    auto output = torch::empty({b, i, j, k}, A.options());

    dim3 grid(b, i, j);
    dim3 block(256, 1);
    einsum_kernel<<<grid, block>>>(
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

# Compile and load the CUDA extension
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