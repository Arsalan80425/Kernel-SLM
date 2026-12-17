import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear and reduction operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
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
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_ops_kernel(const float* input, float* output, int out_features, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* batch_input = input + batch_idx * out_features;
    float sum_val = 0.0f;
    float max_val = -INFINITY;

    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        float val = batch_input[i];
        sum_val += val;
        max_val = fmaxf(max_val, val);
    }

    sum_val = block_reduce_sum(sum_val);
    max_val = block_reduce_sum(max_val);

    if (threadIdx.x == 0) {
        float mean_val = sum_val / out_features;
        float lse1 = logf(block_reduce_sum(expf(max_val) * out_features)) + max_val;
        float lse2 = logf(block_reduce_sum(expf(lse1) * out_features)) + lse1;
        output[batch_idx] = lse2;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int out_features) {
    int batch_size = input.size(0);
    torch::Tensor output = torch::empty({batch_size, 1}, input.options());
    fused_ops_kernel<<<batch_size, 256>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        out_features,
        batch_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int out_features);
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
        return fused_ops.fused_ops_cuda(x, self.linear.out_features)