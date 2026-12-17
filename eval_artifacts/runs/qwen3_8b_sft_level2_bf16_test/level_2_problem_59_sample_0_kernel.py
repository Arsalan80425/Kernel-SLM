import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, Swish, and scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_swish_kernel(
    const float* A,
    const float* B,
    const float* bias,
    float scaling_factor,
    float* C,
    int M,
    int K,
    int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int batch = idx / N;
    int feature = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[batch * K + k] * B[k * N + feature];
    }
    sum += bias[feature];

    float swish = sum * (1.0f / (1.0f + expf(-sum)));
    C[idx] = swish * scaling_factor;
}

torch::Tensor fused_gemm_swish_cuda(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor bias,
    float scaling_factor) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    int total_elements = M * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gemm_swish_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        C.data_ptr<float>(),
        M,
        K,
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_swish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        A = x
        B = self.matmul.weight.t()
        bias = self.matmul.bias
        return fused_ops.fused_gemm_swish_cuda(A, B, bias, self.scaling_factor)