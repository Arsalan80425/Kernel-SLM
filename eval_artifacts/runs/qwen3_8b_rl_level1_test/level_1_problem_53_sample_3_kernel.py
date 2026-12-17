import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused min reduction kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        val = fminf(val, __shfl_down_sync(0xffffffff, val, offset));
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
    if (warp_id == 0) {
        val = (lane_id < num_warps) ? shm[lane_id] : INFINITY;
        val = warp_reduce_min(val);
    }
    return val;
}

__global__ void min_reduction_kernel(const float* input, float* output, int dim_size, int input_stride, int output_stride) {
    int batch_idx = blockIdx.x;
    int batch_offset = batch_idx * input_stride;

    float min_val = INFINITY;

    for (int i = threadIdx.x; i < dim_size; i += blockDim.x) {
        int input_idx = batch_offset + i * input_stride;
        min_val = fminf(min_val, input[input_idx]);
    }

    min_val = block_reduce_min(min_val);

    if (threadIdx.x == 0) {
        output[batch_idx * output_stride] = min_val;
    }
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    int dim_size = input.size(dim);
    int input_stride = input.stride(dim);
    int output_stride = input.stride(dim);

    auto output = torch::empty({input.numel() / dim_size}, input.options());

    int block_size = 256;
    int grid_size = output.numel();

    min_reduction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        input_stride,
        output_stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
min_reduction = load_inline(
    name='min_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_reduction_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return min_reduction.min_reduction_cuda(x, self.dim)