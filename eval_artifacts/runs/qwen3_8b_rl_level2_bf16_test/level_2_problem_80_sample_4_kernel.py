import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + max + mean + GELU CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_gemm_max_mean_gelu_kernel(
    const float* A, const float* B, const float* bias, const float* weight,
    float* output, int M, int K, int N, int max_dim, int B_size
) {
    int batch = blockIdx.x;
    int i = threadIdx.x;

    // Compute GEMM (C = A * B^T + bias)
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[k * M + batch] * B[k * N + i] + bias[i];
    }
    float c = sum * weight[i];

    // Compute max along specified dimension
    float max_val = -INFINITY;
    for (int j = threadIdx.x; j < max_dim; j += blockDim.x) {
        max_val = fmaxf(max_val, output[j * B_size + batch]);
    }
    __shared__ float smax[256];
    smax[threadIdx.x] = max_val;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < blockDim.x; j *= 2) {
            max_val = fmaxf(max_val, smax[j]);
        }
        smax[0] = max_val;
    }
    __syncthreads();
    max_val = (threadIdx.x == 0) ? smax[0] : -INFINITY;

    // Compute mean across batches
    float sum_mean = 0.0f;
    for (int j = threadIdx.x; j < B_size; j += blockDim.x) {
        sum_mean += output[j * N + max_dim + i];
    }
    __shared__ float s_sum_mean[256];
    s_sum_mean[threadIdx.x] = sum_mean;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < blockDim.x; j *= 2) {
            sum_mean += s_sum_mean[j];
        }
    }
    __syncthreads();
    float mean = (threadIdx.x == 0) ? sum_mean / B_size : 0.0f;

    // Apply GELU and write output
    float gelu = 0.5f * c * (1.0f + tanhf(0.7978845608f * (c + 0.044715f * c * c * c)));
    output[max_dim * B_size + batch + i * B_size] = (c - mean) * gelu;
}

torch::Tensor fused_gemm_max_mean_gelu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor weight,
    int max_dim, int B_size
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto output = torch::empty({N, B_size}, A.options());

    dim3 grid(B_size);
    dim3 block(N);
    fused_gemm_max_mean_gelu_kernel<<<grid, block>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, max_dim, B_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_max_mean_gelu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor weight,
    int max_dim, int B_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_max_mean_gelu_kernel', 'fused_gemm_max_mean_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        A = self.gemm.weight
        B = self.gemm.bias
        bias = self.gemm.bias
        weight = self.gemm.weight
        M = x.size(0)
        K = x.size(1)
        N = self.gemm.out_features
        B_size = x.size(0)
        return fused_ops.fused_gemm_max_mean_gelu_cuda(
            x, A, B, weight, self.max_dim, B_size
        )