import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + max + mean + GELU CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_max_mean_gelu_kernel(
    const float* A, const float* B, float* C, float* max_vals, float* mean_vals,
    int M, int K, int N, int stride_A, int stride_B, int stride_C, int stride_max, int stride_mean) {

    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // Load A and B into shared memory
    int row = blockIdx.x;
    int col = tid;
    if (row < M && col < K) {
        sdata[tid] = A[row * stride_A + col];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Warp-level GEMM
    float sum = 0.0f;
    for (int i = 0; i < (K + 31) / 32; ++i) {
        int a_idx = (tid + i * 32) * stride_A;
        int b_idx = (tid + i * 32) * stride_B;
        float a_val = (row < M && a_idx < stride_A) ? A[a_idx] : 0.0f;
        float b_val = (col < K && b_idx < stride_B) ? B[b_idx] : 0.0f;
        sum += a_val * b_val;
    }

    // Compute max and mean
    float max_val = -INFINITY;
    float sum_val = 0.0f;
    for (int i = 0; i < N; ++i) {
        int c_idx = row * N + i;
        float val = C[c_idx];
        max_val = fmaxf(max_val, val);
        sum_val += val;
    }

    // Write max and mean to shared memory
    sdata[tid] = max_val;
    __syncthreads();
    float mean_val = sum_val / N;

    // Write results
    C[row * N + tid] = max_val;
    max_vals[row] = max_val;
    mean_vals[row] = mean_val;
}

torch::Tensor gemm_max_mean_gelu_cuda(torch::Tensor A, torch::Tensor B, int M, int K, int N) {
    auto C = torch::empty({M, N}, A.options());
    auto max_vals = torch::empty({M}, A.options());
    auto mean_vals = torch::empty({M}, A.options());

    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem_size = block_size * sizeof(float);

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
        B = x
        M = self.gemm.out_features
        K = self.gemm.in_features
        N = B.size(1)
        C = fused_ops.gemm_max_mean_gelu_cuda(A, B, M, K, N)
        return C