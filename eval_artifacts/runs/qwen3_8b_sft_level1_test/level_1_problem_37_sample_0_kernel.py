import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for Frobenius norm normalization
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x / WARP_SIZE)) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);

    return val;
}

__global__ void frobenius_norm_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        output[idx] = val * val;
    }
}

__global__ void reduce_sum_kernel(float* output, const float* input, int num_elements) {
    const int block_size = 256;
    const int num_blocks = (num_elements + block_size - 1) / block_size;
    const int grid_size = (num_blocks + 255) / 256;

    const int lane = threadIdx.x % WARP_SIZE;
    const int wid = threadIdx.x / WARP_SIZE;

    float sum = 0.0f;
    if (threadIdx.x < num_elements) {
        sum = input[threadIdx.x];
    }

    sum = block_reduce_sum(sum, &shared[32 * wid]);

    if (lane == 0) {
        output[wid] = sum;
    }
}

__global__ void final_reduce_kernel(float* output, const float* input, int num_blocks) {
    extern __shared__ float shared[];
    const int block_idx = blockIdx.x;
    const int lane = threadIdx.x % WARP_SIZE;
    const int wid = threadIdx.x / WARP_SIZE;

    float sum = 0.0f;
    if (threadIdx.x < num_blocks) {
        sum = input[threadIdx.x];
    }

    sum = block_reduce_sum(sum, &shared[32 * wid]);

    if (lane == 0) {
        output[wid] = sum;
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto input_contig = input.contiguous();
    auto output = torch::empty_like(input_contig);
    
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    frobenius_norm_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );

    const int num_blocks = (num_elements + block_size - 1) / block_size;
    const int grid_size2 = (num_blocks + 255) / 256;
    const int shared_mem = 32 * (num_blocks + 255) / 256;

    reduce_sum_kernel<<<grid_size2, block_size, shared_mem>>>(
        output.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );

    const int grid_size3 = (num_blocks + 255) / 256;
    const int shared_mem2 = 32 * grid_size3;
    final_reduce_kernel<<<grid_size3, block_size, shared_mem2>>>(
        output.data_ptr<float>(),
        output.data_ptr<float>(),
        num_blocks
    );

    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm_cuda = load_inline(
    name='frobenius_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = frobenius_norm_cuda.frobenius_norm_cuda(x)
        return x / norm