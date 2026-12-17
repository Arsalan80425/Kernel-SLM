import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, GroupNorm, Swish, and Multiply operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_groupnorm_swish_mul_kernel(
    const float* weight, const float* bias, const float* weight_mul,
    const float* x, float* out,
    int M, int K, int N,
    int group_size, int num_groups,
    float eps) {

    extern __shared__ float sdata[];
    float* sum_shared = sdata;
    float* sum_sq_shared = sdata + (blockDim.x / 2);

    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    // GEMM computation
    float sum = 0.0f;
    for (int k = tid; k < K; k += stride) {
        sum += x[row * K + k] * weight[k];
    }

    // Shared memory storage
    sum_shared[tid] = sum;
    __syncthreads();

    // Block reduction for sum
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sum_shared[tid] += sum_shared[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        sum_shared[0] += bias[row % num_groups];
    }

    // Second reduction for sum_sq
    float sum_sq = 0.0f;
    for (int k = tid; k < K; k += stride) {
        float val = x[row * K + k] * weight[k];
        sum_sq += val * val;
    }

    sum_sq_shared[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sum_sq_shared[tid] += sum_sq_shared[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        float mean = sum_shared[0] / K;
        float var = sum_sq_shared[0] / K - mean*mean;
        float inv_std = rsqrtf(var + eps);
        out[row * N] = (sum_shared[0] + bias[row % num_groups]) * inv_std * weight_mul[row % num_groups] * (1.0f + tanhf(sum_shared[0] + bias[row % num_groups]));
    }
}

torch::Tensor gemm_groupnorm_swish_mul_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor weight_mul,
    int num_groups,
    float eps) {

    int M = x.size(0);
    int K = weight.size(0);
    int N = weight_mul.size(0);

    auto out = torch::empty({M, N}, x.options());

    dim3 grid(M);
    dim3 block(256);
    size_t shmem = 2 * 256 * sizeof(float);

    fused_gemm_groupnorm_swish_mul_kernel<<<grid, block, shmem>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        weight_mul.data_ptr<float>(),
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        M, K, N,
        K, num_groups,
        eps
    );

    return out;
}
"""

cpp_src = """
torch::Tensor gemm_groupnorm_swish_mul_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor weight_mul,
    int num_groups,
    float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_groupnorm_swish_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        return fused_ops.gemm_groupnorm_swish_mul_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.multiply_weight,
            self.group_norm.num_groups,
            self.group_norm.eps
        )