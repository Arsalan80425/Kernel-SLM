import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Smooth L1 Loss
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

__global__ void smooth_l1_kernel(const float* predictions, const float* targets, float* loss, int num_elements) {
    extern __shared__ float sdata[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float sum_abs = 0.0f;
    float sum_sq = 0.0f;

    for (int i = idx; i < num_elements; i += blockDim.x * gridDim.x) {
        float diff = predictions[i] - targets[i];
        float abs_diff = fabsf(diff);
        sum_abs += abs_diff;
        sum_sq += diff * diff;
    }

    sdata[threadIdx.x] = sum_abs;
    sdata[threadIdx.x + blockDim.x] = sum_sq;
    __syncthreads();

    sum_abs = block_reduce_sum(sdata[threadIdx.x]);
    sum_sq = block_reduce_sum(sdata[threadIdx.x + blockDim.x]);

    if (threadIdx.x == 0) {
        float total_abs = sum_abs;
        float total_sq = sum_sq;
        float loss_val = (total_abs < 1.0f) ? (0.5f * total_abs * total_abs) : (total_abs - 0.5f);
        loss[0] = loss_val;
    }
}

torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int num_elements = predictions.numel();
    auto loss = torch::zeros({}, predictions.options());
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    smooth_l1_kernel<<<grid_size, block_size, 2 * block_size * sizeof(float)>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        loss.data_ptr<float>(),
        num_elements
    );
    return loss;
}
"""

cpp_src = """
torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Compile and load the CUDA extension
smooth_l1_extension = load_inline(
    name='smooth_l1_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['smooth_l1_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return smooth_l1_extension.smooth_l1_cuda(predictions, targets)