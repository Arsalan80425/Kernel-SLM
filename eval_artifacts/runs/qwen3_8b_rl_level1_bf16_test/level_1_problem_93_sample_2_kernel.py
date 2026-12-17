import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    if (wid == 0) {
        val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* out, int row_size) {
    int row = blockIdx.x;
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    float val = 0.0f;

    for (int i = lane; i < row_size; i += 32) {
        val += (mask[row * row_size + i] ? x[row * row_size + i] : 0.0f);
    }

    val = block_reduce_sum(val);

    if (lane == 0) {
        out[row * row_size + wid] = val;
    }
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask) {
    int batch_size = x.size(0);
    int row_size = x.size(1);
    auto out = torch::empty_like(x);

    int block_size = 256;
    int grid_size = batch_size;

    masked_cumsum_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        mask.data_ptr<bool>(),
        out.data_ptr<float>(),
        row_size
    );

    return out;
}
"""

cpp_src = """
torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask);
"""

# Load the CUDA extension
masked_cumsum = load_inline(
    name='masked_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['masked_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, mask):
        return masked_cumsum.masked_cumsum_cuda(x, mask)