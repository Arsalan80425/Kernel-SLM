import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused softmax
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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

__global__ void softmax_kernel(const float* input, float* output, int dim, int size) {
    int batch = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;

    // Compute max
    float max_val = -INFINITY;
    for (int i = tid; i < size; i += blockDim.x) {
        max_val = fmaxf(max_val, input[batch * size + i]);
    }
    max_val = block_reduce_max(max_val);

    // Compute sum of exp
    float sum = 0.0f;
    for (int i = tid; i < size; i += blockDim.x) {
        sum += expf(input[batch * size + i] - max_val);
    }
    sum = block_reduce_sum(sum);

    // Compute softmax and write output
    for (int i = tid; i < size; i += blockDim.x) {
        output[batch * size + i] = expf(input[batch * size + i] - max_val) / sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(dim);
    int size = input.numel() / batch_size;
    dim3 grid(batch_size);
    dim3 block(256);
    softmax_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
softmax_extension = load_inline(
    name='softmax_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_extension.softmax_cuda(x, 1)