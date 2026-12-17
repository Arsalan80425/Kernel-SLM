import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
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
    return warp_reduce_sum(val);
}

__global__ void fused_gemm_sum_scale_kernel(
    const float* input, const float* weight, float* output,
    int input_size, float scaling_factor, int batch_size
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* input_ptr = input + batch_idx * input_size;
    const float* weight_ptr = weight;

    float sum = 0.0f;

    // First warp handles first 32 elements
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        sum += input_ptr[i] * weight_ptr[i];
    }

    // Block reduction
    sum = block_reduce_sum(sum);

    // Apply scaling and write to output
    if (threadIdx.x == 0) {
        output[batch_idx] = sum * scaling_factor;
    }
}

torch::Tensor fused_gemm_sum_scale_cuda(
    torch::Tensor input, torch::Tensor weight, float scaling_factor
) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    torch::Tensor output = torch::empty({batch_size, hidden_size}, input.options());

    const int block_size = 256;
    fused_gemm_sum_scale_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        scaling_factor,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sum_scale_cuda(
    torch::Tensor input, torch::Tensor weight, float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sum_scale_cuda(x, self.weight, self.scaling_factor)