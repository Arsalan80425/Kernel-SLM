import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for min reduction along a specified dimension
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

__global__ void min_reduction_kernel(const float* input, float* output, int N, int D1, int D2) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    const float* batch_ptr = input + batch_idx * D1 * D2;
    float min_val = INFINITY;

    for (int i = tid; i < D1; i += blockDim.x) {
        const float* row_ptr = batch_ptr + i * D2;
        for (int j = 0; j < D2; ++j) {
            min_val = fminf(min_val, row_ptr[j]);
        }
    }

    min_val = block_reduce_min(min_val);

    if (tid == 0) {
        output[batch_idx] = min_val;
    }
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported for this kernel");
    int N = input.size(0);
    int D1 = input.size(1);
    int D2 = input.size(2);

    torch::Tensor output = torch::empty(N, input.options());
    const int block_size = 256;
    min_reduction_kernel<<<N, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, D1, D2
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
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return min_reduction.min_reduction_cuda(x, self.dim)