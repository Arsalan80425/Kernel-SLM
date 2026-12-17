import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Frobenius norm normalization
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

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
    val = warp_reduce_sum(val);
    return val;
}

__global__ void frobenius_norm_kernel(const float* input, float* output, int num_elements) {
    extern __shared__ float sdata[];
    float* shared = sdata;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        float square = val * val;
        shared[threadIdx.x] = square;
    } else {
        shared[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float sum = block_reduce_sum(shared[threadIdx.x]);

    if (threadIdx.x == 0) {
        sum = sqrtf(sum);
        sdata[0] = sum;
    }
    __syncthreads();

    if (idx < num_elements) {
        output[idx] = input[idx] / sdata[0];
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    size_t shared_mem_size = (block_size + 1) * sizeof(float);
    
    frobenius_norm_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.const_data_ptr<float>(), 
        output.data_ptr<float>(), 
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm = load_inline(
    name='frobenius_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return frobenius_norm.frobenius_norm_cuda(x)