import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM + Mul + LeakyReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_mul_leaky_relu_kernel(
    const float* A, const float* B, const float* bias,
    float multiplier, float negative_slope,
    float* output, int M, int K, int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M * N) return;

    int m = row / N;
    int n = row % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[k * N + n];
    }
    sum += bias[n];
    sum *= multiplier;

    output[row] = (sum > 0.0f) ? sum : negative_slope * sum;
}

torch::Tensor fused_gemm_mul_leaky_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, 
    float multiplier, float negative_slope
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 256;
    int num_blocks = (M * N + block_size - 1) / block_size;

    fused_gemm_mul_leaky_relu_kernel<<<num_blocks, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        multiplier,
        negative_slope,
        output.data_ptr<float>(),
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_mul_leaky_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, 
    float multiplier, float negative_slope
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_mul_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return fused_ops.fused_gemm_mul_leaky_relu_cuda(
            self.gemm.weight, self.gemm.bias, x, 
            self.multiplier, self.leaky_relu.negative_slope
        )