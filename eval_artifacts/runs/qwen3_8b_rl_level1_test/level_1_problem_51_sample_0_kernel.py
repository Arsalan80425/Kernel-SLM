import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_max_index(int v) {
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

__device__ __forceinline__ int block_reduce_max_index(int v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max_index(v);
    __shared__ int shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -1;
    v = warp_reduce_max_index(v);
    return v;
}

__global__ void argmax_kernel(const float* input, int* output, int dim_size, int block_size) {
    const int batch_idx = blockIdx.x;
    const float* batch_ptr = input + batch_idx * dim_size;

    float max_val = -INFINITY;
    int max_idx = -1;

    for (int i = threadIdx.x; i < dim_size; i += blockDim.x) {
        float val = batch_ptr[i];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    max_val = block_reduce_max(max_val);
    max_idx = block_reduce_max_index(max_idx);

    if (threadIdx.x == 0) {
        output[batch_idx] = max_idx;
    }
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    TORCH_CHECK(input.dim() == 3, "Input must be 3D");
    TORCH_CHECK(input.size(1) == 4096, "dim1 must be 4096");
    TORCH_CHECK(input.size(2) == 4095, "dim2 must be 4095");

    int batch_size = input.size(0);
    auto output = torch::empty({batch_size}, input.options().dtype(torch::kInt64));

    const int block_size = 256;
    argmax_kernel<<<batch_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<int64_t>(),
        4095,
        block_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

argmax_ext = load_inline(
    name='argmax_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmax_ext.argmax_cuda(x, self.dim)