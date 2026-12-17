import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LogSoftmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void log_softmax_kernel(const float* input, float* output, int N, int D) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= N) return;

    const float* row_ptr = input + row * D;
    float* out_ptr = output + row * D;

    float max_val = -INFINITY;
    for (int i = tid; i < D; i += blockDim.x) {
        max_val = fmaxf(max_val, row_ptr[i]);
    }
    max_val = block_reduce_max(max_val);

    float sum_exp = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        sum_exp += expf(row_ptr[i] - max_val);
    }
    sum_exp = block_reduce_sum(sum_exp);

    float log_sum = logf(sum_exp);
    for (int i = tid; i < D; i += blockDim.x) {
        out_ptr[i] = row_ptr[i] - max_val - log_sum;
    }
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int D = input.size(1);

    const int block_size = 256;
    int grid_size = N;

    log_softmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D);

    return output;
}
"""

cpp_src = """
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
log_softmax_cuda = load_inline(
    name='log_softmax_cuda',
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
        return log_softmax_cuda.log_softmax_cuda(x, self.dim)