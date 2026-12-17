import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear + sum + max + mean + logsumexp operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_kernel(const float* input, float* output, int out_features) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Load input data for this batch element
    const float* batch_input = input + batch_idx * out_features;
    float sum = 0.0f;
    float max_val = -INFINITY;
    float sum_exp1 = 0.0f;
    float sum_exp2 = 0.0f;

    for (int i = tid; i < out_features; i += blockDim.x) {
        float val = batch_input[i];
        sum += val;
        max_val = fmaxf(max_val, val);
        sum_exp1 += expf(val);
        sum_exp2 += expf(val);
    }

    // Block-wide reduction for sum and max
    sum = block_reduce_sum(sum);
    max_val = block_reduce_sum(max_val);

    // Compute mean and logsumexp
    float mean = sum / out_features;
    float log_sum_exp1 = logf(sum_exp1) + max_val;
    float log_sum_exp2 = logf(sum_exp2) + max_val;

    // Write final results
    output[batch_idx * 4] = mean;
    output[batch_idx * 4 + 1] = log_sum_exp1;
    output[batch_idx * 4 + 2] = log_sum_exp2;
    output[batch_idx * 4 + 3] = log_sum_exp2;
}

torch::Tensor fused_ops_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int out_features = input.size(1);
    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    fused_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input);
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
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(self.linear(x))