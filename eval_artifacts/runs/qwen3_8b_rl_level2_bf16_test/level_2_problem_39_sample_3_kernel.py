import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM + scaling + BatchNorm
source = """
#include <torch/extension.h>

__global__ void fused_gemm_bn_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var,
    const float* scale, float eps, float* output,
    int M, int K, int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;

    int m = idx / N;
    int n = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[m*K + k] * weight[k*N + n];
    }

    float mean = running_mean[n];
    float inv_std = 1.0f / sqrtf(running_var[n] + eps);
    float scaled = sum * scale[n] * inv_std;

    output[m*N + n] = (scaled + bias[n]) * inv_std;
}

torch::Tensor fused_gemm_bn_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor scale, float eps
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());
    int total_elements = M * N;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gemm_bn_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        scale.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor scale, float eps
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
            x, self.gemm.weight, self.gemm.bias,
            self.bn.running_mean, self.bn.running_var, self.scale, self.bn.eps
        )