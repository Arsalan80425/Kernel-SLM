import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused GEMM + Bias, Hardtanh + Mish, and GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void gemm_bias_kernel(const float* A, const float* B, const float* bias, float* C, int M, int K, int N) {
    extern __shared__ float s_A[];
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    int K_per_thread = (K + WARP_SIZE - 1) / WARP_SIZE;

    // Load A rows into shared memory
    for (int k = tid; k < K_per_thread * WARP_SIZE; k += blockDim.x) {
        int a_idx = k * K + row;
        s_A[k % WARP_SIZE] = (k / WARP_SIZE) < K ? A[a_idx] : 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int k = tid; k < K_per_thread * WARP_SIZE; k += blockDim.x) {
        int a_idx = k * K + row;
        sum += s_A[k % WARP_SIZE] * B[k * N];
    }
    sum = block_reduce_sum(sum);

    // Apply bias and write to output
    if (tid == 0) {
        C[row * N] = sum + bias[row];
    }
}

torch::Tensor gemm_bias_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto C = torch::empty({M, N}, A.options());

    dim3 grid(M);
    dim3 block(256);
    size_t shared_size = (K + 255) / 256 * sizeof(float);

    gemm_bias_kernel<<<grid, block, shared_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}

__device__ __forceinline__ float hardtanh_mish(float x) {
    float h = fminf(fmaxf(x, -1.0f), 1.0f);
    float sinh_x = sinh(x);
    float tanh_x = tanhf(x);
    return h * tanh_x * (1.0f + tanh_x * sinh_x / (expf(x) + expf(-x)));
}

__global__ void activation_kernel(float* x, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        x[idx] = hardtanh_mish(x[idx]);
    }
}

torch::Tensor activation_cuda(torch::Tensor x) {
    int size = x.numel();
    auto output = torch::empty_like(x);
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    activation_kernel<<<grid_size, block_size>>>(output.data_ptr<float>(), size);
    return output;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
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
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__global__ void groupnorm_kernel(const float* x, float* y, const float* gamma, const float* beta, int N, int C, int H, int W, int G, float eps) {
    int n = blockIdx.x / G;
    int g = blockIdx.x % G;
    int c_start = g * (C / G);
    int c_end = (g + 1) * (C / G);

    int tid = threadIdx.x;
    int num_elements = (H * W) / WARP_SIZE;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        int h = (i * W) / W;
        int w = (i * W) % W;
        int c = c_start + i * (C / G) / W;

        int idx = ((n * C + c) * H + h) * W + w;
        float val = x[idx];

        sum += val;
        sum_sq += val * val;
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    float mean = sum / (H * W);
    float var = (sum_sq - sum * mean) / (H * W) + eps;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        int h = (i * W) / W;
        int w = (i * W) % W;
        int c = c_start + i * (C / G) / W;

        int idx = ((n * C + c) * H + h) * W + w;
        float val = x[idx];
        float normalized = (val - mean) / sqrtf(var);

        normalized = fmaxf(fminf(normalized, 1.0f), -1.0f);
        y[idx] = normalized * gamma[c] + beta[c];
    }
}

torch::Tensor groupnorm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int G = num_groups;

    auto y = torch::empty_like(x);

    dim3 grid(N * G);
    dim3 block(256);

    groupnorm_kernel<<<grid, block>>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W, G, eps
    );

    return y;
}

torch::Tensor gemm_bias_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor activation_cuda(torch::Tensor x);
torch::Tensor groupnorm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);

cpp_src = """
torch::Tensor gemm_bias_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor activation_cuda(torch::Tensor x);
torch::Tensor groupnorm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_bias_cuda', 'activation_cuda', 'groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.hardtanh = nn.Hardtanh()
        self.mish = nn.Mish()
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)

    def forward(self, x):
        x = custom_ops.gemm_bias_cuda(self.gemm.weight, self.gemm.bias, self.bias)
        x = custom_ops.activation_cuda(x)
        x = custom_ops.groupnorm_cuda(x, self.groupnorm.weight, self.groupnorm.bias, self.groupnorm.num_groups, self.groupnorm.eps)
        return x