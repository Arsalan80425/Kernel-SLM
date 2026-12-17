import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused min reduction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_min(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_min(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : INFINITY;
    val = warp_reduce_min(val);
    return val;
}

__global__ void min_reduction_kernel(const float* input, float* output, int dim1, int dim2, int batch_size) {
    const int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = input + row * dim1 * dim2;
    float min_val = INFINITY;

    for (int i = threadIdx.x; i < dim2; i += blockDim.x) {
        for (int j = 0; j < dim1; j += 32) {
            const int idx = i * dim1 + j;
            if (idx < dim1) {
                min_val = fminf(min_val, row_ptr[idx]);
            }
        }
    }

    min_val = block_reduce_min(min_val);
    if (threadIdx.x == 0) {
        output[row] = min_val;
    }
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    const int dim1 = input.size(dim);
    const int dim2 = input.numel() / input.size(dim);
    auto output = torch::empty({input.size(0)}, input.options());
    const int block_size = 256;
    const int grid_size = input.size(0);
    min_reduction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim1,
        dim2,
        input.size(0)
    );
    return output;
}
"""

cpp_src = """
torch::Tensor min_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_min_cuda = load_inline(
    name='fused_min_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_min_cuda.min_reduction_cuda(x, self.dim)