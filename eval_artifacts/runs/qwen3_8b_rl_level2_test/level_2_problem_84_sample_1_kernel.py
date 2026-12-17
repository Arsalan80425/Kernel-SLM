import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM, BatchNorm, scaling, and softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_gemm_bn_scale_softmax_kernel(
    const float *weight, const float *bias, const float *gamma, const float *beta,
    const float *running_mean, const float *running_var, const float *scale,
    float eps, int M, int K, int N, float *output
) {
    const int batch = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    // GEMM: C = A * B^T + bias
    float *gemm_output = output + batch * N;
    for (int i = tid; i < K; i += stride) {
        float acc = 0.0f;
        for (int k = i; k < K; k += stride) {
            acc += __ldg(weight + k * N) * __ldg(__global__ float const*(__restrict__)(__intptr_t)input + batch * K + k);
        }
        gemm_output[i] = acc + __ldg(bias + i);
    }

    // BatchNorm: normalize and apply gamma/beta
    const float *mean = running_mean + batch;
    const float *var = running_var + batch;
    float *bn_output = gemm_output;
    for (int i = tid; i < N; i += stride) {
        float inv_std = rsqrtf(__ldg(var) + eps);
        bn_output[i] = (bn_output[i] - __ldg(mean)) * inv_std * __ldg(gamma + i) + __ldg(beta + i);
    }

    // Scaling
    for (int i = tid; i < N; i += stride) {
        bn_output[i] *= __ldg(scale);
    }

    // Softmax: compute max, sum, and exp
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += stride) {
        max_val = fmaxf(max_val, bn_output[i]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < N; i += stride) {
        sum += expf(bn_output[i] - max_val);
    }
    sum = block_reduce_sum(sum);

    // Write final softmax values
    for (int i = tid; i < N; i += stride) {
        output[batch * N + i] = expf(bn_output[i] - max_val - logf(sum));
    }
}

torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
    torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean,
    torch::Tensor running_var, torch::Tensor scale, float eps
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());
    const int block_size = 256;
    dim3 grid(M);
    fused_gemm_bn_scale_softmax_kernel<<<grid, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        scale.data_ptr<float>(),
        eps,
        M, K, N,
        output.data_ptr<float>()
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_softmax_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
    torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean,
    torch::Tensor running_var, torch::Tensor scale, float eps
);
"""

# Compile and load the CUDA extension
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
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_scale_softmax_cuda(
            x, self.gemm.weight, self.gemm.bias, 
            self.bn.weight, self.bn.bias, 
            self.bn.running_mean, self.bn.running_var, 
            self.scale, self.bn.eps
        )