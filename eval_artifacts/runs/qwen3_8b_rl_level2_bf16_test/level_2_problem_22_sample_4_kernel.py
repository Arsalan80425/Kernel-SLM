```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused matrix multiplication, scaling, clamping, logsumexp, and Mish activation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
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

__device__ __forceinline__ float block_reduce_sum_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum_max(v);
    return v;
}

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, float* output, int batch_size, int input_size, int hidden_size, float scale_factor, float clamp_min, float clamp_max) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_input = input + row * input_size;
    const float* weight_ptr = weight;
    const float* bias_ptr = bias;

    // GEMM: C = A * B^T + bias
    float* C = output + row * hidden_size;
    for (int j = threadIdx.x; j < hidden_size; j += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            sum += row_input[k] * weight_ptr[k * hidden_size + j];
        }
        C[j] = sum + bias_ptr[j];
    }
    __syncthreads();

    // Scale and add
    for (int j = threadIdx.x; j < hidden_size; j += blockDim.x) {
        C[j] *= scale_factor;
        C[j] += C[j];
        C[j] = fmaxf(clamp_min, fminf(C[j], clamp_max));
    }
    __syncthreads();

    // LogSumExp
    float sum = block_reduce_sum(C[threadIdx.x]);
    float max_val = block_reduce_max(C[threadIdx.x]);
    sum = block_reduce_sum_max(C[threadIdx.x]);
    sum = (sum - max_val) + max_val;

    // Mish activation
    float x = sum;
    float sigmoid_x = 1.0f / (1.0f + expf(-x));
    float tanh_x = tanhf(x);
    C[threadIdx.x] = x * sigmoid_x * tanh_x;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scale_factor, float clamp_min, float clamp_max) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);
    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    fused_ops_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size,
        scale_factor,
        clamp_min,
        clamp_max
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scale_factor, float clamp_min, float clamp_max);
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
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min