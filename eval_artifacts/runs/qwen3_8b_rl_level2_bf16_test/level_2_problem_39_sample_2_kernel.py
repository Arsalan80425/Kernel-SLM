import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, and batch normalization
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void fused_gemm_bn_kernel(
    const float* weight,
    const float* bias,
    const float* scale,
    const float* running_mean,
    const float* running_var,
    float* output,
    int M,
    int K,
    int N,
    float eps,
    float momentum
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= M) return;

    // GEMM with bias
    float val = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        val += weight[k * N] * input[batch_idx * K + k] + bias[k];
    }
    val = scale[batch_idx * N] * val;

    // BatchNorm
    float mean = running_mean[batch_idx * N];
    float inv_std = 1.0f / sqrtf(running_var[batch_idx * N] + eps);
    output[batch_idx * N] = val * inv_std - mean;
}

torch::Tensor fused_gemm_bn_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float momentum
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    torch::Tensor output = torch::empty({M, N}, input.options());

    dim3 grid(M);
    dim3 block(256);
    fused_gemm_bn_kernel<<<grid, block>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        eps,
        momentum
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float momentum
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.scale,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.bn.momentum
        )