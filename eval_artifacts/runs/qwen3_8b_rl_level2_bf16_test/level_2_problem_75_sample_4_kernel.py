import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for GEMM, GroupNorm, Min, and Bias
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

// cuBLAS-based GEMM with bias
__global__ void gemm_kernel(const float* A, const float* B, float* C, const float* bias, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    sum += bias[col];
    C[row * N + col] = sum;
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    gemm_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, K, N
    );

    return C;
}

// Fused GroupNorm + Min + Bias kernel
__global__ void group_norm_min_bias_kernel(const float* input, float* output, const float* bias, 
                                          int N, int C, int S, int num_groups, int group_size) {
    extern __shared__ float shm[];
    int group = blockIdx.x;
    int n = group / num_groups;
    int c = group % num_groups;
    int start = n * C + c * group_size;
    int elements = S * group_size;

    // Load elements into shared memory
    for (int i = threadIdx.x; i < elements; i += blockDim.x) {
        int idx = start + i;
        if (idx < N * C) shm[i] = input[idx];
    }
    __syncthreads();

    // Compute sum for mean and variance
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < elements; i += blockDim.x) {
        sum += shm[i];
        sum_sq += shm[i] * shm[i];
    }
    __syncthreads();

    float mean = sum / elements;
    float variance = (sum_sq / elements) - (mean * mean);

    // Normalize and track min
    float min_val = INFINITY;
    for (int i = threadIdx.x; i < elements; i += blockDim.x) {
        float val = (shm[i] - mean) / sqrtf(variance + 1e-5f);
        val += bias[i % group_size];  // Apply bias
        output[n * C + c * group_size + i % group_size] = val;
        min_val = fminf(min_val, val);
    }
    __syncthreads();

    // Write min to output
    if (threadIdx.x == 0) {
        output[n * C + c * group_size + group_size - 1] = min_val;
    }
}

torch::Tensor group_norm_min_bias_cuda(torch::Tensor input, torch::Tensor bias, int num_groups) {
    int N = input.size(0);
    int C = input.size(1);
    int S = input.size(2);
    int group_size = C / num_groups;

    auto output = torch::empty({N, C, 1, 1}, input.options());
    int grid_size = num_groups;
    int block_size = 256;
    size_t shm_size = (S * group_size + block_size - 1) / block_size * sizeof(float);

    group_norm_min_bias_kernel<<<grid_size, block_size, shm_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        N, C, S, num_groups, group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor group_norm_min_bias_cuda(torch::Tensor input, torch::Tensor bias, int num_groups);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_cuda', 'group_norm_min_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = custom_ops.gemm_cuda(self.gemm.weight, x, self.bias)
        x = custom_ops.group_norm_min_bias_cuda(x, self.bias, self.group_norm.num_groups)
        return x