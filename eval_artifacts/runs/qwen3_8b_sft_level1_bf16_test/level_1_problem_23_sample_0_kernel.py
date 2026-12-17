import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused softmax CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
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

__global__ void fused_softmax_kernel(const float *input, float *output, int dim_size) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;

    float max_val = -INFINITY;
    for (int i = tid; i < dim_size; i += blockDim.x) {
        max_val = fmaxf(max_val, input[batch_idx * dim_size + i]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < dim_size; i += blockDim.x) {
        sum += expf(input[batch_idx * dim_size + i] - max_val);
    }
    sum = block_reduce_sum(sum);
    const float inv_sum = 1.0f / sum;

    for (int i = tid; i < dim_size; i += blockDim.x) {
        output[batch_idx * dim_size + i] = expf(input[batch_idx * dim_size + i] - max_val) * inv_sum;
    }
}

torch::Tensor fused_softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Softmax only supports dim=1");
    int batch_size = input.size(0);
    int dim_size = input.size(1);
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256;
    fused_softmax_kernel<<<batch_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_softmax = load_inline(
    name='fused_softmax',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_softmax.fused_softmax_cuda(x, 1)