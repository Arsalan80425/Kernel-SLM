import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused softmax kernel
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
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

__global__ void softmax_kernel(const float* input, float* output, int N, int D) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= N) return;

    float max_val = -INFINITY;
    for (int i = tid; i < D; i += blockDim.x) {
        max_val = fmaxf(max_val, input[row * D + i]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        sum += expf(input[row * D + i] - max_val);
    }
    sum = block_reduce_sum(sum);
    const float inv_sum = 1.0f / sum;

    for (int i = tid; i < D; i += blockDim.x) {
        output[row * D + i] = expf(input[row * D + i] - max_val) * inv_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Softmax only supports dim=1");
    TORCH_CHECK(input.dim() >= 2, "Input must have at least 2 dimensions");
    const int N = input.size(0);
    const int D = input.size(1);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int grid_size = N;
    softmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D);
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
softmax_cuda = load_inline(
    name='softmax_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_cuda.softmax_cuda(x, 1)