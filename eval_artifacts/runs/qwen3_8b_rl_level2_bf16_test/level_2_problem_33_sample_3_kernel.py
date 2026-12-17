import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM + scaling + BatchNorm1d
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_scale_bn_kernel(const float* A, const float* B, float* C, const float* scale, 
                                           const float* gamma, const float* beta, 
                                           const float* running_mean, const float* running_var, 
                                           float eps, int M, int K, int N) {
    extern __shared__ float smem[];
    int tile_size = 32;
    int row = blockIdx.x;
    int col = threadIdx.x;

    // Load A and B to shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        smem[i * tile_size + threadIdx.x] = A[row * K + i];
    }
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        smem[K * tile_size + j * tile_size + threadIdx.x] = B[j * K + threadIdx.x];
    }
    __syncthreads();

    // GEMM loop
    float sum = 0.0f;
    for (int i = 0; i < K; i += tile_size) {
        for (int j = threadIdx.x; j < tile_size; j++) {
            int a_idx = row * K + (i + j);
            int b_idx = (threadIdx.x + i) * N + col;
            if (a_idx < row * K + K && b_idx < (threadIdx.x + i) * N + N) {
                sum += smem[a_idx] * smem[b_idx];
            }
        }
    }

    // Apply scale and batch norm
    float scaled_sum = sum * scale[col];
    float inv_std = 1.0f / sqrtf((running_var[col] + eps));
    float normalized = (scaled_sum - running_mean[col]) * inv_std;
    C[row * N + col] = normalized * gamma[col] + beta[col];
}

torch::Tensor fused_gemm_scale_bn_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale, 
                                       torch::Tensor gamma, torch::Tensor beta, 
                                       torch::Tensor running_mean, torch::Tensor running_var, 
                                       float eps) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 32;
    dim3 grid(M);
    dim3 block(block_size);

    size_t smem_size = (K + block_size) * sizeof(float);

    fused_gemm_scale_bn_kernel<<<grid, block, smem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), 
        C.data_ptr<float>(), scale.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        eps, M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_bn_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale, 
                                       torch::Tensor gamma, torch::Tensor beta, 
                                       torch::Tensor running_mean, torch::Tensor running_var, 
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
            self.gemm.weight, self.gemm.bias, x,
            self.scale, self.bn.weight, self.bn.bias,
            self.bn.running_mean, self.bn.running_var,
            self.bn.eps
        )