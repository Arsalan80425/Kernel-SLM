import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, and batch normalization
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_gemm_scale_bn_kernel(
    const float* weight, const float* bias,
    const float* input, const float* scale,
    float* output,
    const float* running_mean, const float* running_var,
    float eps, float momentum,
    int M, int K, int N) {

    extern __shared__ float smem[];
    float* sum_ptr = smem;
    float* sum_sq_ptr = smem + (1 << 16);

    int row = blockIdx.x;
    int tid = threadIdx.x;

    // First pass: compute sum and sum_sq
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < K; i += blockDim.x) {
        int input_idx = row * K + i;
        float val = input[input_idx];
        val = val * scale[i];  // Apply scaling
        sum += val;
        sum_sq += val * val;
    }

    // Warp-level reduction
    float warp_sum = warp_reduce_sum(sum);
    float warp_sum_sq = warp_reduce_sum(sum_sq);

    if (tid == 0) {
        *sum_ptr = warp_sum;
        *sum_sq_ptr = warp_sum_sq;
    }

    __syncthreads();

    // Second pass: compute mean and variance
    float total_sum = sum_ptr[0];
    float total_sum_sq = sum_sq_ptr[0];

    float mean = total_sum / K;
    float var = (total_sum_sq / K) - (mean * mean);

    // Update running statistics
    float inv_std = rsqrtf(var + eps);
    atomicAdd(running_mean + row, (mean - running_mean[row]) * momentum);
    atomicAdd(running_var + row, (var - running_var[row]) * momentum);

    // Apply batch norm
    float normalized = (input[row * K + tid] * scale[tid] - mean) * inv_std;
    output[row * N + tid] = normalized * weight[tid] + bias[tid];
}

torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float momentum) {

    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    dim3 grid(M);
    dim3 block(256);
    size_t shared_mem = (1 << 16) * sizeof(float);

    fused_gemm_scale_bn_kernel<<<grid, block, shared_mem>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        momentum,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float momentum);
"""

# Load the CUDA extension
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
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.scale,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.bn.momentum
        )