import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM, scaling, and batch norm CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_scale_bn_kernel(
    const float* A, const float* B, const float* scale, const float* gamma, const float* beta,
    const float* running_mean, const float* running_var, float* output, int M, int K, int N, float eps) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int A_idx = row * K + k;
        int B_idx = k * N;
        float val = A[A_idx] * B[B_idx];
        sum += val;
    }

    float mean = running_mean[row];
    float var = running_var[row];
    float inv_std = rsqrtf(var + eps);
    float scaled_val = sum * scale[row] * gamma[row] * inv_std + beta[row];
    output[row] = scaled_val;
}

torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor scale, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_scale_bn_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), scale.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor scale, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_scale_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        return fused_ops.fused_gemm_scale_bn_cuda(
            self.gemm.weight, self.gemm.bias, x,
            self.scale, self.bn.weight, self.bn.bias,
            self.bn.running_mean, self.bn.running_var, self.bn.eps
        )