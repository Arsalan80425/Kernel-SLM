import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, BatchNorm, GELU, and ReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_bn_gelu_relu_kernel(
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float inv_std,
    int M,
    int K,
    int N,
    float* output
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const float* A = weight;
    const float* B = bias;
    const float* gamma_ptr = gamma;
    const float* beta_ptr = beta;
    const float* running_mean_ptr = running_mean;
    const float* running_var_ptr = running_var;
    const float inv_std_val = inv_std;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int A_idx = k * N + row;
        int B_idx = k;
        sum += A[A_idx] * B[B_idx];
    }

    const float mean = running_mean[row];
    const float var = running_var[row];
    const float inv_std_val = 1.0f / sqrtf(var + 1e-5f);
    const float x = (sum - mean) * inv_std_val;

    const float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    const float relu = fmaxf(gelu, 0.0f);

    output[row] = gamma_ptr[row] * relu + beta_ptr[row];
}

torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float inv_std
) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const int block_size = 256;
    const int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_bn_gelu_relu_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        inv_std,
        M,
        K,
        N,
        output.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float inv_std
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
        weight = self.gemm.weight
        bias = self.gemm.bias
        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        running_mean = self.batch_norm.running_mean
        running_var = self.batch_norm.running_var
        inv_std = self.batch_norm.weight / torch.sqrt(running_var + 1e-5)

        return fused_ops.fused_gemm_bn_gelu_relu_cuda(
            x,
            weight,
            bias,
            gamma,
            beta,
            running_mean,
            running_var,
            inv_std
        )