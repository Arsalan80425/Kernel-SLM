import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM and softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_softmax_kernel(const float* A, const float* B, float* C, int l, int k, int i, int j) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= i * j * k) return;

    int b = idx / (j * k);
    int remainder = idx % (j * k);
    int jj = remainder / k;
    int kk = remainder % k;

    float sum = 0.0f;
    for (int ll = 0; ll < l; ++ll) {
        float a_val = A[b * i * j * l + jj * i * l + ll];
        float b_val = B[ll * k + kk];
        sum += a_val * b_val;
    }

    float max_val = -INFINITY;
    for (int ll = 0; ll < l; ++ll) {
        float a_val = A[b * i * j * l + jj * i * l + ll];
        float b_val = B[ll * k + kk];
        max_val = fmaxf(max_val, a_val * b_val);
    }

    float sum_exp = 0.0f;
    for (int ll = 0; ll < l; ++ll) {
        float val = A[b * i * j * l + jj * i * l + ll] * B[ll * k + kk] - max_val;
        sum_exp += expf(val);
    }

    float inv_sum = 1.0f / sum_exp;
    C[b * i * j * k + jj * i * k + kk] = inv_sum * sum;
}

torch::Tensor fused_gemm_softmax_cuda(torch::Tensor A, torch::Tensor B) {
    int b = A.size(0);
    int i = A.size(1);
    int j = A.size(2);
    int l = A.size(3);
    int k = B.size(1);

    auto output = torch::empty({b, i, j, k}, A.options());
    int total_elements = b * i * j * k;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gemm_softmax_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        l,
        k,
        i,
        j
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_softmax_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_ops.fused_gemm_softmax_cuda(A, B)