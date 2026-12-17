import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for cross entropy loss
source = """
#include <torch/extension.h>
#include <math.h>

#define WARP_SIZE 32

__device__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return val;
}

__device__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return val;
}

__global__ void cross_entropy_kernel(const float *predictions, const int *targets, float *output, int batch_size, int num_classes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const int target = targets[idx];
    const int base_idx = idx * num_classes;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < num_classes; i += blockDim.x) {
        max_val = fmaxf(max_val, predictions[base_idx + i]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_classes; i += blockDim.x) {
        sum += expf(predictions[base_idx + i] - max_val);
    }
    sum = block_reduce_sum(sum);
    const float log_sum = logf(sum) + max_val;

    const float loss = logf(expf(predictions[base_idx + target] - max_val) / sum) - log_sum;
    output[idx] = loss;
}

torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets) {
    const int batch_size = predictions.size(0);
    const int num_classes = predictions.size(1);
    torch::Tensor output = torch::empty({batch_size}, predictions.options());
    
    const int block_size = 256;
    const int grid_size = (batch_size + block_size - 1) / block_size;
    
    cross_entropy_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        output.data_ptr<float>(),
        batch_size,
        num_classes
    );
    
    return output.sum() / batch_size;
}
"""

cpp_src = """
torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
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