import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, and batchnorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_scale_bn_kernel(
    const float* weight,
    const float* bias,
    const float* x,
    float* output,
    const float* scale,
    const float* bn_weight,
    const float* bn_bias,
    float eps,
    int M,
    int K,
    int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += x[i * K + k] * weight[k * N + j];
    }
    sum += bias[j];
    sum *= scale[j];

    float inv_std = rsqrtf(sum * sum + eps);
    output[idx] = sum * inv_std * bn_weight[j] + bn_bias[j];
}

torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor x,
    torch::Tensor scale,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    float eps) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    int total_elements = M * N;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gemm_scale_bn_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        scale.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        eps,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor x,
    torch::Tensor scale,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    float eps);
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
            self.gemm.weight,
            self.gemm.bias,
            x,
            self.scale,
            self.bn.weight,
            self.bn.bias,
            self.bn.eps
        )