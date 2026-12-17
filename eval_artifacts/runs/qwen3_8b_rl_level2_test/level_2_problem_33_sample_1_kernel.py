import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM, scaling, and BatchNorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_scale_bnorm_kernel(const float* input, const float* scale, const float* gamma, const float* beta,
                                         const float* running_mean, const float* running_var, float eps, float* output,
                                         int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    float val = input[idx] * scale[n];
    float inv_std = rsqrtf(running_var[n] + eps);
    float bn_val = gamma[n] * (val - running_mean[n]) * inv_std + beta[n];
    output[idx] = bn_val;
}

torch::Tensor fused_scale_bnorm_cuda(torch::Tensor input, torch::Tensor scale, torch::Tensor gamma,
                                     torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto output = torch::empty_like(input);
    int M = input.size(0);
    int N = input.size(1);

    const int block_size = 256;
    int num_blocks = (M * N + block_size - 1) / block_size;

    fused_scale_bnorm_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        scale.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        M,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_scale_bnorm_cuda(torch::Tensor input, torch::Tensor scale, torch::Tensor gamma,
                                     torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_scale_bnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        # Perform GEMM with cuBLAS
        x = torch.nn.functional.linear(x, self.gemm.weight, self.gemm.bias)
        # Fuse scaling and batch normalization
        return fused_ops.fused_scale_bnorm_cuda(
            x, self.scale, self.bn.weight, self.bn.bias, 
            self.bn.running_mean, self.bn.running_var, self.bn.eps
        )