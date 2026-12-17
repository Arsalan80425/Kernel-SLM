import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused GEMM, scaling, and BatchNorm
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float shm[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_max(v);

    if (lane == 0) {
        shm[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shm[lane] : -INFINITY;
    if (wid == 0) {
        v = warp_reduce_max(v);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float shm[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_sum(v);

    if (lane == 0) {
        shm[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shm[lane] : 0.0f;
    if (wid == 0) {
        v = warp_reduce_sum(v);
    }
    return v;
}

__global__ void fused_gemm_scale_bn_kernel(const float* weight, const float* bias, const float* input, const float* scale, const float* running_mean, const float* running_var, float* output, int M, int K, int N, float eps, float momentum, bool training) {
    extern __shared__ float sdata[];

    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    int cols_per_thread = (N + blockDim.x - 1) / blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        int input_idx = row * K + i;
        float val = input[input_idx];
        sum += val * weight[i * N + tid];
    }

    sum = block_reduce_sum(sum);

    if (tid == 0) {
        float mean = sum / K;
        float variance = 0.0f;
        for (int i = tid; i < K; i += blockDim.x) {
            int input_idx = row * K + i;
            float val = input[input_idx];
            float centered = val * weight[i * N + tid] - mean;
            variance += centered * centered;
        }
        variance = block_reduce_sum(variance) / K;
        if (training) {
            atomicAdd(running_mean + tid, (mean - running_mean[tid]) * momentum);
            atomicAdd(running_var + tid, (variance - running_var[tid]) * momentum);
        }
        sdata[0] = mean;
        sdata[1] = variance;
    }
    __syncthreads();

    float mean = sdata[0];
    float inv_std = rsqrtf(sdata[1] + eps);

    for (int i = tid; i < N; i += blockDim.x) {
        int input_idx = row * K + i;
        float val = input[input_idx] * weight[i * N + tid] + bias[tid];
        float centered = val - mean;
        float scaled = centered * inv_std * scale[tid];
        output[row * N + i] = scaled;
    }
}

torch::Tensor fused_gemm_scale_bn_cuda(torch::Tensor weight, torch::Tensor bias, torch::Tensor input, torch::Tensor scale, torch::Tensor running_mean, torch::Tensor running_var, float eps, float momentum, bool training) {
    int M = input.size(0);
    int K = input.size(1);
    int N = scale.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = M;

    fused_gemm_scale_bn_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        scale.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        eps,
        momentum,
        training
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_bn_cuda(torch::Tensor weight, torch::Tensor bias, torch::Tensor input, torch::Tensor scale, torch::Tensor running_mean, torch::Tensor running_var, float eps, float momentum, bool training);
"""

# Load CUDA extension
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
            self.gemm.weight, 
            self.gemm.bias, 
            x, 
            self.scale, 
            self.bn.running_mean, 
            self.bn.running_var, 
            self.bn.eps, 
            self.bn.momentum, 
            self.training
        )