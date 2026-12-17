import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel with warp-level reductions and block-level sum
source = """
#include <torch/extension.h>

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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_l1_norm_kernel(const float* input, float* output, int B, int D) {
    const int batch = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        sum += fabsf(input[batch * D + i]);
    }

    sum = warp_reduce_sum(sum);

    if (lane == 0) {
        sum = block_reduce_sum(sum);
    }

    if (warp_id == 0 && lane == 0) {
        const float inv_norm = 1.0f / sum;
        for (int i = tid; i < D; i += blockDim.x) {
            output[batch * D + i] = input[batch * D + i] * inv_norm;
        }
    }
}

torch::Tensor fused_l1_norm_cuda(torch::Tensor input) {
    const int B = input.size(0);
    const int D = input.size(1);
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 512;
    fused_l1_norm_kernel<<<B, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B,
        D
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_l1_norm_cuda(torch::Tensor input);
"""

# Load the optimized CUDA extension
fused_l1_norm = load_inline(
    name='fused_l1_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_l1_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_l1_norm.fused_l1_norm_cuda(x)