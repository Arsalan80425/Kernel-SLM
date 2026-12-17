import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for batched GEMM
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(v);
}

__global__ void max_kernel(const float* input, int size, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx];
    }
    __syncthreads();
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        max_val = fmaxf(max_val, output[i]);
    }
    max_val = block_reduce_max(max_val);
    if (threadIdx.x == 0) {
        output[0] = max_val;
    }
}

torch::Tensor max_cuda(torch::Tensor input) {
    int size = input.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    torch::Tensor output = torch::full({1}, -INFINITY, input.options());
    max_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), size, output.data_ptr<float>());
    return output;
}

torch::Tensor max_cuda(torch::Tensor input) {
    int size = input.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    torch::Tensor output = torch::full({1}, -INFINITY, input.options());
    max_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), size, output.data_ptr<float>());
    return output;
}

torch::Tensor max_cuda(torch::Tensor input) {
    int size = input.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    torch::Tensor output = torch::full({1}, -INFINITY, input.options());
    max_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), size, output.data_ptr<float>());
    return output;
}
"""

cpp_src = """
torch::Tensor max_cuda(torch::Tensor input);
"""

# Load the CUDA extension
max_extension = load_inline(
    name='max_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, A, B):
        return max_extension.max_cuda(A)