import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for linear, sigmoid, and logsumexp operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

// Warp-level max and sum reductions
__device__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

// Block-level max and sum reductions
__device__ float block_reduce_max(float v) {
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

__device__ float block_reduce_sum(float v) {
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

// Fused linear + sigmoid kernel
__global__ void fused_linear_sigmoid_kernel(const float* input, const float* weight, const float* bias, float* output, int input_size, int output_size) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < input_size; i += stride) {
        sum += input[row * input_size + i] * weight[i * output_size + tid];
    }
    sum += bias[tid];

    // Warp-level max reduction for softmax
    float max_val = warp_reduce_max(sum);
    __shared__ float max_shm[32];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    if (lane_id == 0) {
        max_shm[warp_id] = max_val;
    }
    __syncthreads();
    max_val = (lane_id < (blockDim.x / WARP_SIZE)) ? max_shm[lane_id] : -INFINITY;
    max_val = warp_reduce_max(max_val);

    // Compute sigmoid and sum
    float val = expf(sum - max_val);
    float sum_val = warp_reduce_sum(val);
    output[row] = sum_val > 0 ? logf(sum_val) : 0.0f;
}

// Logsumexp kernel
__global__ void logsumexp_kernel(const float* input, float* output, int output_size, int batch_size) {
    const int sample_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float max_val = -INFINITY;
    for (int i = tid; i < output_size; i += stride) {
        max_val = fmaxf(max_val, input[sample_idx * output_size + i]);
    }

    __shared__ float max_shm[32];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    if (lane_id == 0) {
        max_shm[warp_id] = max_val;
    }
    __syncthreads();
    max_val = (lane_id < (blockDim.x / WARP_SIZE)) ? max_shm[lane_id] : -INFINITY;
    max_val = warp_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < output_size; i += stride) {
        sum += expf(input[sample_idx * output_size + i] - max_val);
    }

    sum = warp_reduce_sum(sum);
    output[sample_idx] = sum > 0 ? logf(sum) : 0.0f;
}

torch::Tensor linear_sigmoid_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    const int batch_size = input.size(0);
    const int input_size = input.size(1);
    const int output_size = weight.size(0);

    auto output = torch::empty({batch_size}, input.options());
    const int block_size = 256;
    const int grid_size = batch_size;

    fused_linear_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        output_size
    );

    return output;
}

torch::Tensor logsumexp_cuda(torch::Tensor input) {
    const int batch_size = input.size(0);
    const int output_size = input.size(1);

    auto output = torch::empty({batch_size}, input.options());
    const int block_size = 256;
    const int grid_size = batch_size;

    logsumexp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        output_size,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor linear_sigmoid_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
torch::Tensor logsumexp_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_sigmoid_cuda', 'logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = fused_ops.linear_sigmoid_cuda(x, self.linear1.weight, self.linear1.bias)
        x = fused_ops.logsumexp_cuda(x)
        return x