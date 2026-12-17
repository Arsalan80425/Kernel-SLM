import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cross entropy loss
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void cross_entropy_kernel(const float* predictions, const int* targets, float* loss, 
                                    int batch_size, int num_classes) {
    const int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const int tid = threadIdx.x;
    const int target_idx = targets[batch_idx];
    float sum_exp = 0.0f;

    // Compute sum(exp(predictions))
    for (int i = tid; i < num_classes; i += blockDim.x) {
        sum_exp += expf(predictions[i * batch_size + batch_idx]);
    }

    sum_exp = block_reduce_sum(sum_exp);

    // Compute loss for this batch
    if (tid == 0) {
        float log_sum_exp = logf(sum_exp);
        loss[batch_idx] = log_sum_exp - predictions[target_idx * batch_size + batch_idx];
    }
}

torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets) {
    TORCH_CHECK(predictions.dim() == 2, "Predictions must be 2D");
    TORCH_CHECK(targets.dim() == 1, "Targets must be 1D");
    TORCH_CHECK(predictions.size(0) == targets.size(0), "Batch sizes must match");
    TORCH_CHECK(predictions.size(1) == targets.max().item<int64_t>() + 1, "Class sizes must match");

    const int batch_size = predictions.size(0);
    const int num_classes = predictions.size(1);
    auto loss = torch::zeros(batch_size, predictions.options());

    const int block_size = 256;
    cross_entropy_kernel<<<batch_size, block_size>>>(
        predictions.const_data_ptr<float>(),
        targets.const_data_ptr<int64_t>(),
        loss.mutable_data_ptr<float>(),
        batch_size,
        num_classes
    );

    return loss.sum() / batch_size;
}
"""

cpp_src = """
torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Compile and load the CUDA extension
cross_entropy_ext = load_inline(
    name='cross_entropy_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return cross_entropy_ext.cross_entropy_cuda(predictions, targets)