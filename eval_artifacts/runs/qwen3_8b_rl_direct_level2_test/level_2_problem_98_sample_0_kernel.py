import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused matmul, avgpool, gelu, scale, and max
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__global__ void fused_kernel(
    const float* matmul_weights, const float* matmul_bias,
    const float* input, float* output,
    int batch_size, int in_features, int out_features,
    int pool_kernel_size, float scale_factor
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int num_warps = blockDim.x / WARP_SIZE;

    // Load input and compute matmul
    float val = input[batch_idx * in_features + tid];
    val = val * matmul_weights[tid * out_features] + matmul_bias[tid];

    // Apply GELU and scale
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    val = gelu * scale_factor;

    // Apply max reduction
    float max_val = val;
    for (int i = 1; i < pool_kernel_size; ++i) {
        int idx = batch_idx * in_features + tid + i * in_features;
        if (idx < batch_size * in_features) {
            float next_val = input[idx] * matmul_weights[tid * out_features] + matmul_bias[tid];
            next_val = 0.5f * next_val * (1.0f + tanhf(0.7978845608f * (next_val + 0.044715f * next_val * next_val * next_val)));
            next_val = next_val * scale_factor;
            max_val = fmaxf(max_val, next_val);
        }
    }

    // Block reduction for max
    max_val = block_reduce_max(max_val);

    // Write output
    if (tid == 0) {
        output[batch_idx] = max_val;
    }
}

torch::Tensor fused_op(
    torch::Tensor input,
    torch::Tensor matmul_weights,
    torch::Tensor matmul_bias,
    int pool_kernel_size,
    float scale_factor
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = matmul_weights.size(0);

    auto output = torch::empty({batch_size}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    fused_kernel<<<grid_size, block_size>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        pool_kernel_size,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(
    torch::Tensor input,
    torch::Tensor matmul_weights,
    torch::Tensor matmul_bias,
    int pool_kernel_size,
    float scale_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_op(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.avg_pool.kernel_size[0],
            self.scale_factor
        )