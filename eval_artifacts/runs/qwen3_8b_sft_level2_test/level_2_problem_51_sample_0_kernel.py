import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* A, const float* B, const float* bias,
    const float* original_x, float* output,
    int M, int K, int N
) {
    int i = blockIdx.x;
    if (i >= M) return;

    // Load matrix A (input to linear)
    const float* A_i = A + i * K;
    
    // Compute GEMM: x = A_i * B + bias
    float* x = output + i * N;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A_i[k * K] * B[k * N + n];
        }
        x[n] = sum + bias[n];
    }
    
    // Compute global mean, logsumexp, GELU, and residual
    float mean_val = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        mean_val += x[n];
    }
    mean_val /= N;
    
    float logsumexp_val = -INFINITY;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float temp = x[n] - mean_val;
        logsumexp_val = fmaxf(logsumexp_val, temp);
    }
    logsumexp_val = logf(logsumexp_val) + mean_val;
    
    // GELU
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float val = logsumexp_val;
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        x[n] = val * cdf;
    }
    
    // Residual add
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        x[n] += original_x[i * N + n];
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor original_x) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    
    auto output = torch::empty({M, N}, A.options());
    int threads = 256;
    int blocks = (M + threads - 1) / threads;
    
    fused_ops_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        original_x.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor original_x);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.subtract = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        A = self.gemm.weight
        B = self.gemm.bias
        original_x = x
        return fused_ops.fused_ops_cuda(A, B, self.subtract, original_x)