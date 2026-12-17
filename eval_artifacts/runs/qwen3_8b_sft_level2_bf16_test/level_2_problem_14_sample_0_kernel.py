import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, sum, and scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_sum_scale_kernel(const float* A, const float* B, float* C, int M, int K, int N, float alpha, float beta) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    float partial_sum = 0.0f;

    // GEMM computation
    for (int i = tid; i < K; i += block_size) {
        float val = A[row * K + i] * B[i * N + tid];
        partial_sum += val;
    }

    // Sum reduction
    for (int s = block_size / 2; s > 0; s >>= 1) {
        partial_sum += __shfl_down_sync(0xffffffff, partial_sum, s);
    }

    // Write result
    if (tid == 0) {
        C[row * N] = (partial_sum * alpha) * beta;
    }
}

torch::Tensor fused_gemm_sum_scale_cuda(torch::Tensor A, torch::Tensor B, float alpha, float beta) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());
    int block_size = 256;
    int grid_size = M;

    fused_gemm_sum_scale_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N,
        alpha, beta
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sum_scale_cuda(torch::Tensor A, torch::Tensor B, float alpha, float beta);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sum_scale_cuda(x, self.weight, 0.5, self.scaling_factor)