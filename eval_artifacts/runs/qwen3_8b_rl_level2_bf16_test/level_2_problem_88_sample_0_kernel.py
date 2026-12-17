import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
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

__global__ void fused_gemm_groupnorm_swish_mul_swish_kernel(
    const float *A, const float *B, float *C,
    const float *multiply_weight,
    float *running_mean, float *running_var,
    float eps, int M, int K, int N, int num_groups, int C_per_group
) {
    int tile_idx = blockIdx.x;
    int total_tiles = (M * N + TILE_SIZE - 1) / TILE_SIZE;

    if (tile_idx >= total_tiles) return;

    int row = tile_idx / N;
    int col = tile_idx % N;

    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sum += A[row * K + k] * B[k * N + col];
    }
    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        C[row * N + col] = sum;
    }

    __syncthreads();

    if (row >= M || col >= N) return;

    int group = (row * N + col) / C_per_group;
    int g = group % num_groups;

    float x = C[row * N + col];
    float mean = running_mean[g * C_per_group + threadIdx.x];
    float var = running_var[g * C_per_group + threadIdx.x];
    x = (x - mean) / sqrtf(var + eps);
    x = x * torch::sigmoid(x);
    x = x * multiply_weight[threadIdx.x];
    x = x * torch::sigmoid(x);
    C[row * N + col] = x;
}

torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor C, float eps) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    int tile_size = 1024;
    int num_blocks = (M * N + tile_size - 1) / tile_size;

    dim3 grid(num_blocks);
    dim3 block(tile_size);

    fused_gemm_groupnorm_swish_mul_swish_kernel<<<grid, block>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        nullptr, nullptr, nullptr, eps, M, K, N, 1, N
    );

    return C;
}

torch::Tensor fused_groupnorm_cuda(torch::Tensor x, torch::Tensor running_mean, torch::Tensor running_var, float eps, int num_groups, int C_per_group) {
    int M = x.size(0);
    int N = x.size(1);
    int tile_size = 1024;
    int num_blocks = (M * N + tile_size - 1) / tile_size;

    dim3 grid(num_blocks);
    dim3 block(tile_size);

    fused_gemm_groupnorm_swish_mul_swish_kernel<<<grid, block>>>(
        nullptr, nullptr, x.data_ptr<float>(),
        nullptr, running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        eps, 1, N, M, num_groups, C_per_group
    );

    return x;
}

torch::Tensor fused_swish_mul_swish_cuda(torch::Tensor x, torch::Tensor multiply_weight) {
    int M = x.size(0);
    int N = x.size(1);
    int tile_size = 1024;
    int num_blocks = (M * N + tile_size - 1) / tile_size;

    dim3 grid(num_blocks);
    dim3 block(tile_size);

    fused_gemm_groupnorm_swish_mul_swish_kernel<<<grid, block>>>(
        nullptr, nullptr, x.data_ptr<float>(),
        multiply_weight.data_ptr<float>(), nullptr, nullptr,
        0.0f, 1, 1, M, 1, N
    );

    return x;
}
"""

cpp_src = """
torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor C, float eps);
torch::Tensor fused_groupnorm_cuda(torch::Tensor x, torch::Tensor running_mean, torch::Tensor running_var, float eps, int num_groups, int C_per_group);
torch::Tensor fused_swish_mul_swish_cuda(torch::Tensor x, torch::Tensor multiply_weight);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'fused_gemm_cuda',
        'fused_groupnorm_cuda',
        'fused_swish_mul_swish_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        x = fused_ops.fused_gemm_cuda(self.gemm.weight, self.gemm.bias, x, self.group_norm.eps)
        x = fused_ops.fused_groupnorm_cuda(x, self.group_norm.running_mean, self.group_norm.running_var, self.group_norm.eps, self.group_norm.num_groups, self.group_norm.num_channels)
        x = fused_ops.fused_swish_mul_swish_cuda(x, self.multiply_weight)
        return x