import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused max and sum reduction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

__global__ void log_softmax_kernel(const float* input, float* output, int N, int D) {
    extern __shared__ float smem[];
    int i = blockIdx.x;
    if (i >= N) return;

    float max_val = -INFINITY;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        max_val = fmaxf(max_val, input[i * D + d]);
    }
    smem[threadIdx.x] = max_val;
    __syncthreads();

    max_val = block_reduce_sum(smem[threadIdx.x]);

    float sum_exp = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sum_exp += expf(input[i * D + d] - max_val);
    }
    smem[threadIdx.x] = sum_exp;
    __syncthreads();

    sum_exp = block_reduce_sum(smem[threadIdx.x]);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        output[i * D + d] = logf(sum_exp) - max_val;
    }
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");
    int N = input.size(0);
    int D = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = N;
    log_softmax_kernel<<<grid_size, block_size, 2 * block_size * sizeof(float)>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, D
    );
    return output;
}
"""

cpp_src = """
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
log_softmax_ext = load_inline(
    name='log_softmax_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['log_softmax_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax_ext.log_softmax_cuda(x, self.dim)