import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_subtract_kernel(const float* A, const float* B, const float* bias, float* output, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    sum += bias[col];
    output[row * N + col] = sum;
}

torch::Tensor fused_gemm_subtract_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto output = torch::empty({M, N}, A.options());
    
    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    
    fused_gemm_subtract_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );
    
    return output;
}

__global__ void fused_globalavgpool_logsumexp_kernel(const float* input, float* output, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = idx * D; i < (idx + 1) * D; ++i) {
        sum += input[i];
    }
    float avg = sum / D;
    float max_val = -INFINITY;
    for (int i = idx * D; i < (idx + 1) * D; ++i) {
        max_val = fmaxf(max_val, input[i]);
    }
    float sum_exp = 0.0f;
    for (int i = idx * D; i < (idx + 1) * D; ++i) {
        sum_exp += expf(input[i] - max_val);
    }
    output[idx] = logf(sum_exp) + max_val;
}

torch::Tensor fused_globalavgpool_logsumexp_cuda(torch::Tensor input) {
    int N = input.size(0);
    int D = input.size(1);
    auto output = torch::empty({N, 1, 1}, input.options());
    
    const int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    
    fused_globalavgpool_logsumexp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, D
    );
    
    return output;
}

__global__ void fused_gelu_residual_kernel(const float* gelu_input, const float* original_x, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = gelu_input[idx];
    val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    output[idx] = val + original_x[idx];
}

torch::Tensor fused_gelu_residual_cuda(torch::Tensor gelu_input, torch::Tensor original_x) {
    int N = gelu_input.size(0);
    auto output = torch::empty_like(gelu_input);
    
    const int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    
    fused_gelu_residual_kernel<<<grid_size, block_size>>>(
        gelu_input.data_ptr<float>(),
        original_x.data_ptr<float>(),
        output.data_ptr<float>(),
        N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_subtract_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor fused_globalavgpool_logsumexp_cuda(torch::Tensor input);
torch::Tensor fused_gelu_residual_cuda(torch::Tensor gelu_input, torch::Tensor original_x);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_subtract_cuda', 'fused_globalavgpool_logsumexp_cuda', 'fused_gelu_residual_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.subtract = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        # Fused Gemm + Subtract
        gemm_output = fused_ops.fused_gemm_subtract_cuda(self.gemm.weight, self.gemm.bias, self.gemm(x))
        
        # Fused GlobalAvgPool + LogSumExp
        avglog_output = fused_ops.fused_globalavgpool_logsumexp_cuda(gemm_output)
        
        # Fused GELU + ResidualAdd
        final_output = fused_ops.fused_gelu_residual_cuda(avglog_output, x)
        
        return final_output