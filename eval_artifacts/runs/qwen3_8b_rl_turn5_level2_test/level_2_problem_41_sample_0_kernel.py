import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + BatchNorm + GELU + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_gemm_bn_gelu_relu_kernel(
    const float* A, const float* B, const float* gamma, const float* beta,
    const float* running_mean, const float* running_var, float eps,
    float* C, int M, int K, int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += A[row * K + i] * B[i * N];
    }

    float mean = running_mean[row];
    float var = running_var[row];
    float inv_std = rsqrtf(var + eps);

    float val = (sum - mean) * inv_std * gamma[row] + beta[row];
    val = 0.5f * (val + sqrtf(val * val + 1.0f));
    val = fmaxf(val, 0.0f);

    C[row] = val;
}

torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_bn_gelu_relu_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_gelu_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_gelu_relu_cuda(
            self.gemm.weight, self.gemm.bias,
            self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.batch_norm.eps
        )