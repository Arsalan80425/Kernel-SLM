import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM, multiplication, and LeakyReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_leakyrelu_kernel(
    const float* A, const float* B, const float* bias, 
    float multiplier, float negative_slope, 
    float* C, int M, int K, int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + blockIdx.y];
    }
    sum += bias[blockIdx.y];

    float val = sum * multiplier;
    C[row * N + blockIdx.y] = val > 0 ? val : val * negative_slope;
}

torch::Tensor fused_gemm_leakyrelu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    float multiplier, float negative_slope
) {
    TORCH_CHECK(A.dim() == 2, "A must be 2D");
    TORCH_CHECK(B.dim() == 2, "B must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    dim3 block(256, N);
    dim3 grid((M + 255) / 256, K);
    
    fused_gemm_leakyrelu_kernel<<<grid, block>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        multiplier, negative_slope, C.data_ptr<float>(), M, K, N
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_leakyrelu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_leakyrelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return fused_ops.fused_gemm_leakyrelu_cuda(
            self.gemm.weight, self.gemm.bias, x,
            self.multiplier, self.leaky_relu.negative_slope
        )