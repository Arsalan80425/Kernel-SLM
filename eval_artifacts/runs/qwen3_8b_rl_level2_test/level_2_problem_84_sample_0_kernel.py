import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for optimized operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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

__global__ void scaled_softmax_kernel(const float* input, float* output, const float* scale, int features) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float max_val = -INFINITY;
    for (int i = tid; i < features; i += stride) {
        max_val = fmaxf(max_val, input[batch_idx * features + i] * scale[0]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < features; i += stride) {
        sum += expf((input[batch_idx * features + i] * scale[0]) - max_val);
    }
    sum = block_reduce_sum(sum);
    const float inv_sum = 1.0f / sum;

    for (int i = tid; i < features; i += stride) {
        output[batch_idx * features + i] = expf((input[batch_idx * features + i] * scale[0]) - max_val) * inv_sum;
    }
}

torch::Tensor scaled_softmax_cuda(torch::Tensor input, torch::Tensor scale) {
    const int batch_size = input.size(0);
    const int features = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    scaled_softmax_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scale.data_ptr<float>(),
        features
    );
    
    return output;
}

__global__ void batchnorm_kernel(const float* input, float* output, 
                                 const float* weight, const float* bias,
                                 const float* running_mean, const float* running_var,
                                 float eps, float momentum, bool training,
                                 int N, int C) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += input[i * C + c];
    }
    sum = warp_reduce_sum(sum);
    sum = block_reduce_sum(sum);
    const float mean = sum / N;
    
    float sum_sq = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum_sq += (input[i * C + c] - mean) * (input[i * C + c] - mean);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    sum_sq = block_reduce_sum(sum_sq);
    const float var = sum_sq / N;
    
    if (training) {
        const float inv_sqrt_var = rsqrtf(var + eps);
        const float gamma = weight[c];
        const float beta = bias[c];
        
        for (int i = tid; i < N; i += blockDim.x) {
            output[i * C + c] = (input[i * C + c] - mean) * inv_sqrt_var * gamma + beta;
        }
    } else {
        const float inv_sqrt_var = rsqrtf(running_var[c] + eps);
        const float gamma = weight[c];
        const float beta = bias[c];
        
        for (int i = tid; i < N; i += blockDim.x) {
            output[i * C + c] = (input[i * C + c] - running_mean[c]) * inv_sqrt_var * gamma + beta;
        }
    }
}

torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             torch::Tensor running_mean, torch::Tensor running_var,
                             float eps, float momentum, bool training) {
    const int N = input.size(0);
    const int C = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    batchnorm_kernel<<<C, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        momentum,
        training,
        N,
        C
    );
    
    return output;
}

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = val;
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B) {
    const int M = A.size(0);
    const int K = A.size(1);
    const int N = B.size(1);
    torch::Tensor C = torch::empty({M, N}, A.options());
    
    const int block_size = 256;
    gemm_kernel<<<M, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        K,
        N
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             torch::Tensor running_mean, torch::Tensor running_var,
                             float eps, float momentum, bool training);
torch::Tensor scaled_softmax_cuda(torch::Tensor input, torch::Tensor scale);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_cuda', 'batchnorm_cuda', 'scaled_softmax_cuda'],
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
        x = custom_ops.gemm_cuda(self.gemm.weight, self.gemm.bias)
        x = custom_ops.batchnorm_cuda(x, self.bn.weight, self.bn.bias,
                                      self.bn.running_mean, self.bn.running_var,
                                      self.bn.eps, self.bn.momentum, self.training)
        x = custom_ops.scaled_softmax_cuda(x, self.scale)
        return x