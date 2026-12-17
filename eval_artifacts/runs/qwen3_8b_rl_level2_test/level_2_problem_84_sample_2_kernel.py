import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM, BatchNorm, Scale, and Softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_bn_scale_softmax_kernel(
    const float* A, const float* B, const float* bias, const float* gamma, const float* beta,
    const float* running_mean, const float* running_var, float inv_std,
    float* output, int M, int K, int N, float eps) {

    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Load B^T into shared memory
    int b_idx = tid * K;
    smem[tid * 2] = B[b_idx];
    smem[tid * 2 + 1] = B[b_idx + N * K];
    __syncthreads();

    // Compute GEMM (A * B^T + bias)
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = A[row * K + k];
        float b = smem[tid * 2 + (k / blockDim.x)];
        sum += a * b;
    }
    sum += bias[row];

    // Apply BatchNorm and Scale
    float bn_val = sum * gamma[row] + beta[row];
    bn_val = (bn_val - running_mean[row]) * inv_std * gamma[row] + beta[row];
    bn_val *= gamma[row];

    // Compute row max and sum
    float max_val = -INFINITY;
    float exp_sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        float val = bn_val * (j == tid ? 1.0f : 0.0f);
        max_val = fmaxf(max_val, val);
        exp_sum += expf(val - max_val);
    }
    float inv_sum = 1.0f / exp_sum;

    // Apply Softmax
    for (int j = 0; j < N; ++j) {
        float val = bn_val * (j == tid ? 1.0f : 0.0f);
        output[row * N + j] = expf(val - max_val) * inv_sum;
    }
}

torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps) {

    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());
    int block_size = 256;
    size_t smem_size = block_size * 2 * sizeof(float);

    fused_gemm_bn_scale_softmax_kernel<<<M, block_size, smem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        1.0f / sqrtf(running_var[0] + eps),
        output.data_ptr<float>(),
        M, K, N, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_scale_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_scale_softmax_cuda(
            self.gemm.weight, self.gemm.bias,
            self.bn.weight, self.bn.bias,
            self.bn.running_mean, self.bn.running_var,
            self.bn.eps
        )