import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, BatchNorm, Scale, and Softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_bn_scale_softmax_kernel(
    const float* A, const float* B, float* C,
    const float* weight, const float* bias,
    const float* running_mean, const float* running_var,
    const float* scale, float eps,
    int M, int K, int N
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load B^T into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sdata[i] = B[i * N + threadIdx.y];
    }
    __syncthreads();

    // Compute GEMM
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += A[row * K + i] * sdata[i];
    }

    // Apply BatchNorm, Scale, and Softmax
    float inv_std = 1.0f / sqrtf(running_var[row] + eps);
    float val = (sum * weight[row] + bias[row]) * scale[row] * inv_std;
    sdata[K] = val;
    __syncthreads();

    // Compute softmax
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, sdata[i * K + row]);
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum_exp += expf(sdata[i * K + row] - max_val);
    }
    __syncthreads();

    float inv_sum = 1.0f / sum_exp;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        C[i * M + row] = expf(sdata[i * K + row] - max_val) * inv_sum;
    }
}

torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor scale, float eps
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({N, M}, A.options());

    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size, K);

    size_t shared_mem_size = K * sizeof(float) + N * sizeof(float);
    fused_gemm_bn_scale_softmax_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        scale.data_ptr<float>(),
        eps,
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor scale, float eps
);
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
            x, self.gemm.weight, self.gemm.bias,
            self.bn.weight, self.bn.bias,
            self.bn.running_mean, self.bn.running_var,
            self.scale, self.bn.eps
        )