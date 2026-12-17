import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU, scaling, and max reduction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__global__ void gelu_scale_max_kernel(const float* input, float* output, float scale_factor, int row_size) {
    extern __shared__ float shm[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float val = -INFINITY;

    for (int i = tid; i < row_size; i += blockDim.x) {
        float x = input[row * row_size + i];
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        val = fmaxf(val, gelu * scale_factor);
    }

    if (tid == 0) {
        shm[0] = block_reduce_max(val);
    }
    __syncthreads();

    output[row] = shm[0];
}

torch::Tensor gelu_scale_max_cuda(torch::Tensor input, float scale_factor) {
    int batch_size = input.size(0);
    int row_size = input.size(1);
    torch::Tensor output = torch::empty(batch_size, input.options());

    const int block_size = 256;
    size_t shared_mem = (block_size + 31) / 32 * sizeof(float);

    gelu_scale_max_kernel<<<batch_size, block_size, shared_mem>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), scale_factor, row_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gelu_scale_max_cuda(torch::Tensor input, float scale_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_scale_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.matmul(x)
        x = self.avg_pool(x.unsqueeze(1)).squeeze(1)
        return fused_ops.gelu_scale_max_cuda(x, self.scale_factor)