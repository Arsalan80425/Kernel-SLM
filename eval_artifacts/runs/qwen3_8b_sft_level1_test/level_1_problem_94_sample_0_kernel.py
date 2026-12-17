import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused MSE computation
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

__global__ void mse_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    for (int i = tid; i < num_elements; i += blockDim.x * gridDim.x) {
        float diff = predictions[i] - targets[i];
        sum += diff * diff;
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        *output = sum / num_elements;
    }
}

torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty({}, predictions.options());
    int num_elements = predictions.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mse_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
mse_extension = load_inline(
    name='mse_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mse_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return mse_extension.mse_cuda(predictions, targets)