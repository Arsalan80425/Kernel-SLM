import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused max reduction along specified dimension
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

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_max(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        v = warp_reduce_max(v);
    }
    return v;
}

__global__ void max_reduction_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float max_val = -INFINITY;

    for (int i = tid; i < total_elements; i += blockDim.x) {
        int idx = row * total_elements + i;
        max_val = fmaxf(max_val, input[idx]);
    }

    max_val = block_reduce_max(max_val);

    if (tid == 0) {
        output[row] = max_val;
    }
}

torch::Tensor max_reduction_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(dim >= 0 && dim < input.dim(), "Invalid dimension");

    int64_t total_elements = input.numel() / input.size(dim);
    int64_t num_rows = input.size(dim);

    torch::Tensor output = torch::empty({num_rows}, input.options());

    const int block_size = 256;
    max_reduction_kernel<<<num_rows, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        total_elements,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
max_reduction = load_inline(
    name='max_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_reduction_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_reduction.max_reduction_cuda(x, self.dim)