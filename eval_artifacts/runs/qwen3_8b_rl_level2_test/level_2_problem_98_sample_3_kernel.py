import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, avgpool, GELU, scale, and max
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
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
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_matmul_avgpool_gelu_scale_max_kernel(
    const float* matmul_weights, const float* matmul_bias,
    const float* input, float* output,
    int in_features, int out_features, int batch_size,
    float scale_factor) {

    extern __shared__ float sdata[];

    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int elements_per_thread = (out_features + blockDim.x - 1) / blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < out_features; i += blockDim.x) {
        int idx = batch_idx * in_features + i;
        float val = input[idx];
        val = val * matmul_weights[i * in_features + batch_idx] + matmul_bias[i];
        val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        val *= scale_factor;
        sum += val;
    }

    sum = block_reduce_sum(sum);

    if (tid == 0) {
        output[batch_idx] = sum / out_features;
    }
}

torch::Tensor fused_matmul_avgpool_gelu_scale_max_cuda(
    torch::Tensor input, torch::Tensor matmul_weights, torch::Tensor matmul_bias,
    torch::Tensor output, float scale_factor) {

    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = matmul_weights.size(0);

    const int block_size = 1024;
    size_t shared_mem = (block_size / WARP_SIZE) * sizeof(float);

    fused_matmul_avgpool_gelu_scale_max_kernel<<<batch_size, block_size, shared_mem>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_features, out_features, batch_size,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_avgpool_gelu_scale_max_cuda(
    torch::Tensor input, torch::Tensor matmul_weights, torch::Tensor matmul_bias,
    torch::Tensor output, float scale_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_avgpool_gelu_scale_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        input = x
        matmul_weights = self.matmul.weight
        matmul_bias = self.matmul.bias
        output = torch.empty_like(x)
        fused_ops.fused_matmul_avgpool_gelu_scale_max_cuda(
            input, matmul_weights, matmul_bias, output, self.scale_factor
        )
        return output