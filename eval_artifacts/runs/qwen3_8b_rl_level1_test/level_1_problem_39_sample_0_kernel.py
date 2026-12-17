import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L2 normalization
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
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void l2_norm_kernel(const float* input, float* output, int N, int D) {
    const int row = blockIdx.x;
    if (row >= N) return;

    const float* row_ptr = input + row * D;
    float sum_sq = 0.0f;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum_sq += row_ptr[i] * row_ptr[i];
    }

    sum_sq = block_reduce_sum(sum_sq);

    const float inv_norm = (sum_sq > 0.0f) ? rsqrtf(sum_sq) : 0.0f;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        output[row * D + i] = row_ptr[i] * inv_norm;
    }
}

torch::Tensor l2_norm_cuda(torch::Tensor input) {
    const int N = input.size(0);
    const int D = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = N;
    l2_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        D
    );
    return output;
}
"""

cpp_src = """
torch::Tensor l2_norm_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
fused_l2_norm = load_inline(
    name='fused_l2_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l2_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_l2_norm.l2_norm_cuda(x)