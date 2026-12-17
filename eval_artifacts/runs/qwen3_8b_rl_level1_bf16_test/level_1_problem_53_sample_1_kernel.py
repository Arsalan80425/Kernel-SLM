import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused min reduction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warpReduceMin(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fminf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float blockReduceMin(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warpReduceMin(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    if (warp_id == 0) {
        v = (lane_id < num_warps) ? shm[lane_id] : INFINITY;
        v = warpReduceMin(v);
    }
    return v;
}

__global__ void min_reduction_kernel(const float* input, float* output, int batch_size, int dim1, int dim2) {
    int b = blockIdx.x;
    int d2 = blockIdx.y;
    int tid = threadIdx.x;

    const int num_warps = blockDim.x / WARP_SIZE;
    const int chunk_size = (dim1 + num_warps - 1) / num_warps;

    float min_val = INFINITY;
    for (int i = tid; i < dim1; i += num_warps) {
        int idx = b * dim1 * dim2 + i * dim2 + d2;
        min_val = fminf(min_val, input[idx]);
    }

    min_val = warpReduceMin(min_val);
    min_val = blockReduceMin(min_val);

    if (tid == 0) {
        output[b * dim2 + d2] = min_val;
    }
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() >= 2, "Input must have at least 2 dimensions");
    TORCH_CHECK(dim >= 0 && dim < input.dim(), "Dimension out of range");

    int batch_size = input.size(0);
    int dim1 = input.size(dim);
    int dim2 = 1;
    for (int i = 0; i < input.dim(); ++i) {
        if (i != dim) dim2 *= input.size(i);
    }

    torch::Tensor output = torch::empty({batch_size, dim2}, input.options());
    int num_blocks = batch_size * dim2;

    dim3 grid(num_blocks);
    dim3 block(256);

    min_reduction_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        dim1,
        dim2
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_reduction_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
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
        return fused_ops.min_reduction_cuda(x, self.dim)