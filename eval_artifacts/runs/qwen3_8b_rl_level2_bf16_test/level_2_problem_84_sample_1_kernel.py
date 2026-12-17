import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused GEMM, BatchNorm, scaling, and softmax
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void fused_gemm_bn_scale_softmax_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    const float* running_mean, const float* running_var,
    const float* scale, const float* shift,
    float eps, float momentum, int M, int K, int N
) {
    extern __shared__ float sdata[];
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;

    // Load input and weight
    float val = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        val += input[batch_idx * K + i] * weight[i * N];
    }

    // Add bias and compute mean
    val += bias[batch_idx];
    sdata[tid] = val;

    __syncthreads();

    // Block-wide max reduction
    float max_val = sdata[tid];
    max_val = block_reduce_max(max_val);

    // Compute sum of exponentials
    float exp_sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        exp_sum += expf((sdata[i * N] - max_val) * scale[0] + shift[0]);
    }
    exp_sum = block_reduce_sum(exp_sum);

    // Compute softmax and apply scaling
    const float inv_exp_sum = 1.0f / exp_sum;
    output[batch_idx * N + tid] = (expf((sdata[tid * N] - max_val) * scale[0] + shift[0]) * inv_exp_sum) * scale[0];
}

torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var,
    torch::Tensor scale, torch::Tensor shift, float eps, float momentum
) {
    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    const dim3 grid(M);
    const dim3 block(256);
    const size_t shared_size = block.x * N * sizeof(float);

    fused_gemm_bn_scale_softmax_kernel<<<grid, block, shared_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        scale.data_ptr<float>(),
        shift.data_ptr<float>(),
        eps,
        momentum,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var,
    torch::Tensor scale, torch::Tensor shift, float eps, float momentum
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_scale_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.shift = nn.Parameter(torch.zeros(scale_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_bn_scale_softmax_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.scale,
            self.shift,
            self.bn.eps,
            self.bn.momentum
        )