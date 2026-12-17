import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA kernel with proper block reduction across multiple warps
source = """
#include <torch/extension.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void smooth_l1_kernel(const float* pred, const float* target, float beta, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float diff = pred[idx] - target[idx];
    float loss = (fabsf(diff) <= beta) ? 0.5f * diff * diff : beta * (fabsf(diff) - 0.5f * beta);

    // Warp-level reduction
    float warp_sum = warp_reduce_sum(loss);
    
    // Write warp sum to shared memory
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;
    
    if (lane == 0) {
        shared[wid] = warp_sum;
    }
    __syncthreads();

    // Block-level reduction across warps
    if (wid == 0) {
        float block_sum = (threadIdx.x < (blockDim.x + 31) / 32) ? shared[threadIdx.x] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            pred[idx] = block_sum / num_elements;
        }
    }
}

torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets, float beta) {
    int num_elements = predictions.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    smooth_l1_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        beta,
        num_elements
    );
    
    return predictions;
}
"""

cpp_src = """
torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets, float beta);
"""

# Load the corrected CUDA extension
smooth_l1_ext = load_inline(
    name='smooth_l1_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['smooth_l1_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        beta = 1.0
        return smooth_l1_ext.smooth_l1_cuda(predictions, targets, beta)