import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for argmin operation
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ int warp_reduce_min(int v, int idx) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = min(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ int block_reduce_min(int v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_min(v, threadIdx.x % WARP_SIZE);
    __shared__ int shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : INFINITY;
    v = warp_reduce_min(v, lane_id);
    return v;
}

__global__ void argmin_kernel(const float* input, int* output, int N, int D, int S) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int min_val = INFINITY;
    int min_idx = 0;
    const float* row = input + idx * S;
    
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float val = row[i * S];
        if (val < min_val) {
            min_val = val;
            min_idx = i;
        }
    }

    min_val = block_reduce_min(min_val);
    min_idx = block_reduce_min(min_idx);

    if (threadIdx.x == 0) {
        output[idx] = min_idx;
    }
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() >= 2, "Input must have at least 2 dimensions");
    TORCH_CHECK(dim >= 1 && dim < input.dim(), "Invalid dim argument");

    int64_t N = input.size(dim);
    int64_t D = input.numel() / input.stride(dim);
    int64_t S = input.stride(dim);

    auto output = torch::empty({N}, input.options());
    const int block_size = 256;
    const int grid_size = N;

    argmin_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<int64_t>(),
        N,
        D,
        S
    );

    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmin_extension = load_inline(
    name='argmin_extension',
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
        return argmin_extension.argmin_cuda(x, self.dim)