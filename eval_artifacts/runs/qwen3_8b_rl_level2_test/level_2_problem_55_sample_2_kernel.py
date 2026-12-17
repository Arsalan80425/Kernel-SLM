import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, WARP_SIZE);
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

__global__ void fused_maxpool_sum_kernel(const float* input, float* output, int input_size, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    const float* input_ptr = input + idx * kernel_size;
    float max_val = -INFINITY;

    for (int i = 0; i < kernel_size; ++i) {
        max_val = fmaxf(max_val, input_ptr[i]);
    }

    float sum_val = max_val;
    sum_val = block_reduce_sum(sum_val);

    if (threadIdx.x == 0) {
        output[idx] = sum_val;
    }
}

torch::Tensor fused_maxpool_sum_cuda(torch::Tensor input, int kernel_size) {
    auto input_size = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (input_size + block_size - 1) / block_size;
    fused_maxpool_sum_kernel<<<grid_size, block_size>>>(input.const_data_ptr<float>(), output.mutable_data_ptr<float>(), input_size, kernel_size);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_maxpool_sum_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_maxpool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.matmul(x)
        x = fused_ops.fused_maxpool_sum_cuda(x, self.max_pool.kernel_size[0])
        x = x * self.scale_factor
        return x