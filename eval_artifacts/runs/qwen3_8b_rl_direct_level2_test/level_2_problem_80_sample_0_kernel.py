import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, max, mean subtraction, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_max_mean_gelu_kernel(
    const float* A, const float* B, float* C, float* max_vals, float* mean_vals,
    int M, int K, int N, int stride_A, int stride_B, int stride_C, int stride_max, int stride_mean
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    // Load A and B into shared memory
    int row = blockIdx.x;
    if (row >= M) return;

    // Load A (row x K)
    for (int i = tid; i < K; i += block_size) {
        sdata[i] = A[row * stride_A + i];
    }
    __syncthreads();

    // Load B (K x N)
    for (int i = tid; i < K; i += block_size) {
        sdata[K + i * N] = B[i * stride_B];
    }
    __syncthreads();

    // Compute C = A * B
    for (int i = tid; i < K; i += block_size) {
        float sum = 0.0f;
        for (int j = 0; j < block_size; j++) {
            int a_idx = (i + j) * stride_A + row;
            int b_idx = (i + j) * stride_B;
            sum += A[a_idx] * B[b_idx];
        }
        C[row * stride_C + tid] = sum;
    }
    __syncthreads();

    // Compute max and mean
    float max_val = -INFINITY;
    float sum = 0.0f;
    for (int i = tid; i < N; i += block_size) {
        max_val = fmaxf(max_val, C[tid * N + i]);
        sum += C[tid * N + i];
    }
    max_vals[row] = max_val;
    mean_vals[row] = sum / N;

    // Compute GELU
    for (int i = tid; i < N; i += block_size) {
        float x = C[tid * N + i] - mean_vals[row];
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        C[tid * N + i] = gelu;
    }
}

torch::Tensor gemm_max_mean_gelu_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N) {
    auto C = torch::empty({M, N}, A.options());
    auto max_vals = torch::empty({M}, A.options());
    auto mean_vals = torch::empty({M}, A.options());

    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem_size = (K + N) * sizeof(float);

    fused_gemm_max_mean_gelu_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        max_vals.data_ptr<float>(), mean_vals.data_ptr<float>(),
        M, K, N, A.stride(0), B.stride(0), C.stride(0), max_vals.stride(0), mean_vals.stride(0)
    );

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_max_mean_gelu_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_max_mean_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        A = self.gemm.weight
        B = self.gemm.bias
        M = x.size(0)
        K = self.gemm.in_features
        N = self.gemm.out_features
        return fused_ops.gemm_max_mean_gelu_cuda(x, B, M, K, N)