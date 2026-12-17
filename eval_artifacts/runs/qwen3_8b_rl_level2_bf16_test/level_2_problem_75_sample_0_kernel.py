import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM, GroupNorm, Min, and Bias
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_gemm_groupnorm_min_bias_kernel(
    const float* A, const float* B, const float* bias, float* C,
    int M, int K, int N, int group_size
) {
    extern __shared__ float sdata[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    // GEMM: C[m][n] = sum_k(A[m][k] * B[k][n])
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int A_idx = m * K + k;
        int B_idx = k * N + n;
        sum += A[A_idx] * B[B_idx];
    }

    // Block reduction for sum
    sum = block_reduce_sum(sum);

    // GroupNorm: compute mean and variance
    if (threadIdx.x % group_size == 0) {
        float mean = sum / group_size;
        float sum_sq = 0.0f;
        for (int k = 0; k < group_size; ++k) {
            int A_idx = m * K + k;
            int B_idx = k * N + n;
            sum_sq += (A[A_idx] * B[B_idx] - mean) * (A[A_idx] * B[B_idx] - mean);
        }
        sum_sq = block_reduce_sum(sum_sq);
        float variance = sum_sq / group_size;
        float inv_std = rsqrtf(variance + 1e-5f);
        sdata[threadIdx.x] = inv_std;
    } else {
        sdata[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Apply GroupNorm and min
    float val = sum * sdata[threadIdx.x];
    val = minf(val, val); // Identity for min

    // Add bias and write to output
    int out_idx = m * N + n;
    C[out_idx] = val + bias[n];
}

torch::Tensor fused_gemm_groupnorm_min_bias_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    int group_size = B.size(1) / N;

    auto output = torch::empty({M, N}, A.options());
    int block_size = 256;
    int grid_size = (M * N + block_size - 1) / block_size;
    size_t shared_mem = block_size * sizeof(float);

    fused_gemm_groupnorm_min_bias_kernel<<<grid_size, block_size, shared_mem>>>(
        A.const_data_ptr<float>(),
        B.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, K, N, group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_min_bias_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_groupnorm_min_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_groupnorm_min_bias_cuda(
            self.gemm.weight, self.gemm.bias, self.bias
        )