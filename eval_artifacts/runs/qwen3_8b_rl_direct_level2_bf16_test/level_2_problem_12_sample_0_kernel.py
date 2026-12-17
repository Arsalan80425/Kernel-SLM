import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, and LeakyReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_scale_leaky_relu_kernel(
    const float* A, const float* B, float* C, float multiplier, float negative_slope,
    int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load A row into shared memory
    float* A_row = sdata;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        A_row[i] = A[row * K + i];
    }
    __syncthreads();

    // Compute C = A * B
    for (int j = 0; j < N; j++) {
        float sum = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            sum += A_row[i] * B[i * N + j];
        }
        C[row * N + j] = sum * multiplier;
    }

    // Apply LeakyReLU
    for (int j = 0; j < N; j++) {
        C[row * N + j] = (C[row * N + j] > 0) ? C[row * N + j] : C[row * N + j] * negative_slope;
    }
}

torch::Tensor gemm_scale_leaky_relu_cuda(
    torch::Tensor A, torch::Tensor B, float multiplier, float negative_slope) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = K * sizeof(float);

    gemm_scale_leaky_relu_kernel<<<grid_size, block_size, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        multiplier, negative_slope, M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_scale_leaky_relu_cuda(torch::Tensor A, torch::Tensor B, float multiplier, float negative_slope);
"""

# Load the CUDA extension
gemm_ext = load_inline(
    name='gemm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_scale_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return gemm_ext.gemm_scale_leaky_relu_cuda(
            self.gemm.weight, self.gemm.bias, self.multiplier, self.leaky_relu.negative_slope
        )