import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, and BatchNorm
source = """
#include <torch/extension.h>

__global__ void fused_gemm_scale_bn_kernel(
    const float* input, const float* weight, const float* bias,
    const float* scale, const float* running_mean, const float* running_var,
    float* output, int M, int K, int N, float eps) {
    
    int batch_idx = blockIdx.x;
    if (batch_idx >= M) return;

    // GEMM: C = A^T * B + bias
    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sum += weight[k * N] * input[batch_idx * K + k];
    }
    sum += bias[batch_idx];

    // Apply scale and BatchNorm
    float inv_std = rsqrtf(running_var[batch_idx] + eps);
    output[batch_idx] = sum * scale[batch_idx] * inv_std - running_mean[batch_idx] * inv_std;
}

torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scale, torch::Tensor running_mean, torch::Tensor running_var) {
    
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    auto output = torch::empty({M, N}, input.options());

    const int block_size = 256;
    fused_gemm_scale_bn_kernel<<<M, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, 1e-5f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scale, torch::Tensor running_mean, torch::Tensor running_var);
"""

# Compile and load the CUDA extension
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
            x, self.gemm.weight, self.gemm.bias,
            self.scale, self.bn.running_mean, self.bn.running_var
        )