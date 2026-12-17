import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused mean reduction CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void mean_kernel(const float *input, float *output, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = idx; i < D; i += blockDim.x * gridDim.x) {
        sum += input[i];
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output[idx] = sum / D;
    }
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported for now");
    int N = input.size(0);
    int D = input.size(1);
    auto output = torch::empty({N}, input.options());
    
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    
    mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        D
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor mean_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
mean_extension = load_inline(
    name='mean_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return mean_extension.mean_cuda(x, self.dim)