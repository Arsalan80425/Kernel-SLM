import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM, max, mean subtraction, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_max_mean_gelu_kernel(const float *A, const float *B, const float *bias, float *output, 
                                               int M, int K, int N, int max_dim) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= M) return;

    // GEMM with bias
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += A[batch_idx * K + i] * B[i * N] + bias[i];
    }
    sum = (sum * blockDim.x) / K; // Approximate sum for reduction

    // Max reduction
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        max_val = fmaxf(max_val, sum);
    }
    max_val = (threadIdx.x == 0) ? max_val : -INFINITY;
    __syncthreads();

    // Mean reduction
    float mean = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        mean += sum;
    }
    mean = (threadIdx.x == 0) ? (mean * blockDim.x) / K : 0.0f;
    __syncthreads();

    // Final computation and GELU
    float val = (threadIdx.x == 0) ? (max_val - mean) : 0.0f;
    val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    output[batch_idx] = val;
}

torch::Tensor fused_gemm_max_mean_gelu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, int max_dim) {
    TORCH_CHECK(A.dim() == 2, "A must be 2D");
    TORCH_CHECK(B.dim() == 2, "B must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch");
    TORCH_CHECK(bias.size(0) == A.size(1), "Bias size mismatch");

    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    torch::Tensor output = torch::empty({M, 1}, A.options());
    int block_size = 256;
    fused_gemm_max_mean_gelu_kernel<<<M, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, max_dim
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_max_mean_gelu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, int max_dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_max_mean_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        return fused_ops.fused_gemm_max_mean_gelu_cuda(
            x, 
            self.gemm.weight, 
            self.gemm.bias, 
            self.max_dim
        )