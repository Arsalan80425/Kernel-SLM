import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LogSoftmax
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void logsoftmax_kernel(const float* input, float* output, int dim, int N) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_elements = blockDim.x;

    // Compute input index
    int idx = 0;
    if (dim == 1) {
        idx = batch_idx * N;
    } else {
        idx = batch_idx * N + tid;
    }

    // Compute max
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        int input_idx = (dim == 1) ? (batch_idx * N) : (batch_idx * N + i);
        max_val = fmaxf(max_val, input[input_idx]);
    }
    max_val = block_reduce_sum(max_val);

    // Compute sum of exp(x - max)
    float sum_exp = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        int input_idx = (dim == 1) ? (batch_idx * N) : (batch_idx * N + i);
        sum_exp += expf(input[input_idx] - max_val);
    }
    sum_exp = block_reduce_sum(sum_exp);

    // Compute log_sum
    float log_sum = logf(sum_exp) + max_val;

    // Apply LogSoftmax
    for (int i = tid; i < N; i += blockDim.x) {
        int input_idx = (dim == 1) ? (batch_idx * N) : (batch_idx * N + i);
        output[input_idx] = input[input_idx] - max_val - log_sum;
    }
}

torch::Tensor logsoftmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() >= 2, "Input must have at least 2 dimensions");
    TORCH_CHECK(dim >= 1 && dim < input.dim(), "Invalid dim argument");

    int N = input.size(dim);
    int batch_size = input.numel() / N;

    auto output = torch::empty_like(input);
    const int block_size = 256;
    logsoftmax_kernel<<<batch_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        N
    );
    return output;
}
"""

cpp_src = """
torch::Tensor logsoftmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
logsoftmax_cuda = load_inline(
    name='logsoftmax_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['logsoftmax_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return logsoftmax_cuda.logsoftmax_cuda(x, self.dim)