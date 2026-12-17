import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear + sigmoid + linear + logsumexp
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_kernel(const float* input, const float* weight1, const float* bias1, const float* weight2, const float* bias2, float* output, int input_size, int hidden_size) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;

    // Linear1: input * weight1^T + bias1
    float x = 0.0f;
    for (int i = tid; i < input_size; i += blockDim.x) {
        x += input[batch_idx * input_size + i] * weight1[i * hidden_size + batch_idx];
    }
    x += bias1[batch_idx];

    // Sigmoid
    x = 1.0f / (1.0f + expf(-x));

    // Linear2: x * weight2^T + bias2
    float y = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        y += x * weight2[batch_idx * output_size + i * output_size + tid];
    }
    y += bias2[batch_idx];

    // LogSumExp
    float max_val = -INFINITY;
    for (int i = tid; i < output_size; i += blockDim.x) {
        max_val = fmaxf(max_val, y + i);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < output_size; i += blockDim.x) {
        sum += expf(y + i - max_val);
    }
    sum = block_reduce_sum(sum);

    output[batch_idx] = logf(sum) + max_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight1, torch::Tensor bias1, torch::Tensor weight2, torch::Tensor bias2) {
    const int batch_size = input.size(0);
    const int input_size = input.size(1);
    const int hidden_size = weight1.size(0);
    const int output_size = weight2.size(0);

    auto output = torch::empty(batch_size, input.options());

    const int block_size = 256;
    const int grid_size = batch_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight1.data_ptr<float>(),
        bias1.data_ptr<float>(),
        weight2.data_ptr<float>(),
        bias2.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        hidden_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight1, torch::Tensor bias1, torch::Tensor weight2, torch::Tensor bias2);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.linear1.weight,
            self.linear1.bias,
            self.linear2.weight,
            self.linear2.bias
        )