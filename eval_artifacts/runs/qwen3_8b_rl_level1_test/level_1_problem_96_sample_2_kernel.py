import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused smooth L1 loss reduction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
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

__global__ void smooth_l1_loss_kernel(const float* predictions, const float* targets, float* output, int num_elements, float beta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float diff = predictions[idx] - targets[idx];
    float loss = (diff * diff) <= beta * beta ? 0.5f * diff * diff : beta * std::abs(diff) - 0.5f * beta * beta;

    float sum = loss;
    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sum;
    }
}

torch::Tensor smooth_l1_loss_cuda(torch::Tensor predictions, torch::Tensor targets, float beta) {
    auto output = torch::zeros({predictions.numel() / predictions.size(dim)}, predictions.options());
    int num_elements = predictions.numel();
    int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    smooth_l1_loss_kernel<<<num_blocks, block_size>>>(
        predictions.const_data_ptr<float>(),
        targets.const_data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        beta
    );

    return output;
}
"""

cpp_src = """
torch::Tensor smooth_l1_loss_cuda(torch::Tensor predictions, torch::Tensor targets, float beta);
"""

# Compile and load the CUDA extension
smooth_l1_extension = load_inline(
    name='smooth_l1_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['smooth_l1_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return smooth_l1_extension.smooth_l1_loss_cuda(predictions, targets, 1.0)