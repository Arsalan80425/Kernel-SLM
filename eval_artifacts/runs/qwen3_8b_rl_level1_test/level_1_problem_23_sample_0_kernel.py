import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused softmax kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_max(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
        v = warp_reduce_max(v);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    v = warp_reduce_sum(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        v = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
        v = warp_reduce_sum(v);
    }
    return v;
}

__global__ void softmax_kernel(const float* input, float* output, int num_elements, int dim_size) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    float max_val = -INFINITY;
    for (int i = tid; i < dim_size; i += blockDim.x) {
        float val = input[batch_idx * dim_size + i];
        max_val = fmaxf(max_val, val);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < dim_size; i += blockDim.x) {
        float val = input[batch_idx * dim_size + i];
        sum += expf(val - max_val);
    }
    sum = block_reduce_sum(sum);

    float inv_sum = 1.0f / sum;
    for (int i = tid; i < dim_size; i += blockDim.x) {
        output[batch_idx * dim_size + i] = expf(input[batch_idx * dim_size + i] - max_val) * inv_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");
    int batch_size = input.size(0);
    int dim_size = input.size(1);
    auto output = torch::empty_like(input);

    int block_size = 256;
    softmax_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.numel(),
        dim_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
softmax_ext = load_inline(
    name='softmax_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_ext.softmax_cuda(x, 1)