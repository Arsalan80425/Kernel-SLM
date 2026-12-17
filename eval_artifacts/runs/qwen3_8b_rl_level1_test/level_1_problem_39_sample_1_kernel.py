import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused L2 normalization
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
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

__global__ void l2_norm_kernel(const float* input, float* output, int dim, int batch_size) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int elements_per_thread = (dim + blockDim.x - 1) / blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const int idx = row * dim + i;
        sum += input[idx] * input[idx];
    }

    sum = block_reduce_sum(sum);

    if (tid == 0) {
        output[row] = sum / dim;
    }
}

torch::Tensor l2_norm_cuda(torch::Tensor input) {
    const int batch_size = input.size(0);
    const int dim = input.size(1);
    auto output = torch::empty(batch_size, input.options());
    
    const int block_size = 256;
    l2_norm_kernel<<<batch_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor l2_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l2_norm_extension = load_inline(
    name='l2_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l2_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / l2_norm_extension.l2_norm_cuda(x)