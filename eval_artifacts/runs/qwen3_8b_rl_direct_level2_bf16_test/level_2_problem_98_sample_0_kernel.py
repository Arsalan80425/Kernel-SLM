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

__device__ __forceinline__ float warp_reduce_max(float v) {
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

__global__ void fused_kernel(
    const float* matmul_weights, const float* matmul_bias,
    const float* input, float* output,
    int batch_size, int in_features, int out_features,
    int pool_kernel_size, float scale_factor
) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;

    // Load input and compute matmul
    float val = 0.0f;
    for (int i = tid; i < in_features; i += blockDim.x) {
        val += input[batch_idx * in_features + i] * matmul_weights[i * out_features + batch_idx];
    }
    val += matmul_bias[batch_idx];

    // Apply GELU and scale
    const float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    // Apply pooling and max reduction
    float max_val = -INFINITY;
    for (int i = 0; i < pool_kernel_size; ++i) {
        const int idx = batch_idx * out_features + ((tid + i) % out_features);
        max_val = fmaxf(max_val, gelu * scale_factor * (idx < out_features ? 1.0f : 0.0f));
    }
    max_val = block_reduce_max(max_val);

    // Write output
    if (tid == 0) {
        output[batch_idx] = max_val;
    }
}

torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor matmul_weights,
    torch::Tensor matmul_bias,
    int pool_kernel_size,
    float scale_factor
) {
    const int batch_size = input.size(0);
    const int in_features = input.size(1);
    const int out_features = matmul_weights.size(0);

    auto output = torch::empty(batch_size, input.options());

    const int block_size = 256;
    const int grid_size = batch_size;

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
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor matmul_weights, torch::Tensor matmul_bias, int pool_kernel_size, float scale_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.avg_pool.kernel_size[0],
            self.scale_factor
        )