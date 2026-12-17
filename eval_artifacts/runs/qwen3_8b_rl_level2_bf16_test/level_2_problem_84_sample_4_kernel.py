import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused GEMM+BN+Scale and Softmax
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_gemm_bn_scale_kernel(
    const float* weight, const float* bias, const float* running_mean,
    const float* running_var, const float* scale, float eps,
    const float* x, float* output, int M, int K, int N) {
    extern __shared__ float sdata[];

    int batch = blockIdx.x;
    int tid = threadIdx.x;

    // Compute column-wise GEMM
    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        float val = x[batch * K + i];
        sum += val * weight[i * N + tid];
    }

    // Block reduction for sum
    sum = block_reduce_sum(sum);

    // Compute mean and variance
    float mean = sum / K;
    float variance = mean * mean;
    for (int i = tid; i < K; i += blockDim.x) {
        float diff = (x[batch * K + i] - mean) * weight[i * N + tid];
        variance += diff * diff;
    }

    variance = block_reduce_sum(variance) / K;
    variance = fmaxf(variance, eps);

    // Compute normalized value
    float inv_std = rsqrtf(variance);
    output[batch * N + tid] = (x[batch * K + i] - mean) * inv_std * weight[i * N + tid] * scale[tid] + bias[tid];
}

__global__ void softmax_kernel(const float* input, float* output, int N) {
    extern __shared__ float sdata[];

    int batch = blockIdx.x;
    int tid = threadIdx.x;

    // Load input values
    float val = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        val = fmaxf(val, input[batch * N + i]);
    }
    val = block_reduce_max(val);

    // Compute sum of exponentials
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += expf(input[batch * N + i] - val);
    }
    sum = block_reduce_sum(sum);

    // Write output
    for (int i = tid; i < N; i += blockDim.x) {
        output[batch * N + i] = expf(input[batch * N + i] - val) / sum;
    }
}

torch::Tensor fused_gemm_bn_scale_cuda(
    torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean,
    torch::Tensor running_var, torch::Tensor scale, float eps,
    torch::Tensor x) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());
    int block_size = 256;
    int grid_size = M;

    fused_gemm_bn_scale_kernel<<<grid_size, block_size, K * sizeof(float)>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        scale.data_ptr<float>(),
        eps,
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int M = input.size(0);
    int N = input.size(1);

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = M;

    softmax_kernel<<<grid_size, block_size, N * sizeof(float)>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_cuda(torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean,
                                       torch::Tensor running_var, torch::Tensor scale, float eps,
                                       torch::Tensor x);
torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_scale_cuda', 'softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))

    def forward(self, x):
        return custom_ops.softmax_cuda(
            custom_ops.fused_gemm_bn_scale_cuda(
                self.gemm.weight, self.gemm.bias, self.bn.running_mean, self.bn.running_var,
                self.scale, self.bn.eps, x
            )
        )