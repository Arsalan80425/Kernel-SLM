import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM, multiplication, and LeakyReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_leaky_relu_kernel(const float* A, const float* B, const float* bias, float* output, int M, int K, int N, float multiplier, float negative_slope) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    // Load bias
    float bias_val = bias[row];

    // Apply LeakyReLU
    float val = (val >= 0.0f) ? val : negative_slope * val;

    // Apply multiplier
    val *= multiplier;

    output[row * N] = val;
}

torch::Tensor fused_gemm_leaky_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_leaky_relu_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        multiplier,
        negative_slope
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_leaky_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return fused_ops.fused_gemm_leaky_relu_cuda(
            self.gemm.weight, 
            self.gemm.bias, 
            self.gemm(x), 
            self.multiplier, 
            self.leaky_relu.negative_slope
        )