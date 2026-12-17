import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, Subtract, GlobalAvgPool, LogSumExp, GELU, and ResidualAdd
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(
    const float* A, const float* B, const float* bias,
    const float* original_x, float* output,
    int M, int K, int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    // GEMM: C = A * B^T + bias
    float c_val = 0.0f;
    for (int k = 0; k < K; ++k) {
        c_val += A[row * K + k] * B[k * N] + bias[k];
    }

    // GlobalAvgPool: avg = c_val / N
    float avg = c_val / N;

    // LogSumExp: log_sum = log(sum(exp(avg)))
    float sum_exp = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum_exp += expf(avg);
    }
    float log_sum = logf(sum_exp);

    // GELU: gelu = 0.5 * x * (1 + tanh(sqrt(2/PI) * (x + 0.044715 * x^3)))
    float gelu = 0.5f * log_sum * (1.0f + tanhf(0.7978845608f * (log_sum + 0.044715f * log_sum * log_sum * log_sum)));

    // ResidualAdd: output = gelu + original_x[row]
    output[row] = gelu + original_x[row];
}

torch::Tensor fused_ops_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor original_x) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M}, original_x.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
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
        return fused_ops.fused_ops_cuda(
            self.gemm.weight, self.gemm.bias, self.subtract, x
        )