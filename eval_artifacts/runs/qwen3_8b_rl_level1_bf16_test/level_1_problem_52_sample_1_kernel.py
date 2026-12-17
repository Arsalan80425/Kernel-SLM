import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused argmin reduction
source = """
#include <torch/extension.h>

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

__global__ void argmin_kernel(const float* input, float* output, int D, int S) {
    int tid = threadIdx.x;
    int batch = blockIdx.x * blockDim.x + tid;
    int total_elements = D * S;

    float min_val = INFINITY;
    int min_idx = 0;

    for (int i = 0; i < total_elements; i += blockDim.x) {
        float val = input[batch * total_elements + i];
        if (val < min_val) {
            min_val = val;
            min_idx = i;
        }
    }

    min_val = block_reduce_min(min_val);
    min_idx = block_reduce_min(min_idx);

    if (tid == 0) {
        output[batch] = min_idx;
    }
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    int D = input.size(dim);
    int S = input.numel() / input.size(dim);
    torch::Tensor output = torch::empty({S}, input.options().dtype(torch::kInt64));
    int block_size = 256;
    int grid_size = S;
    argmin_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<int64_t>(), D, S);
    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
argmin_ext = load_inline(
    name='argmin_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmin_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin_ext.argmin_cuda(x, self.dim)