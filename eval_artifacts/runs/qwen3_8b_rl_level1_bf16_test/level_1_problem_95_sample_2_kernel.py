import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused cross entropy loss
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void cross_entropy_loss_kernel(const float* predictions, const int* targets, float* output, 
                                          int batch_size, int num_classes) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int class_idx = tid;
    float max_val = -INFINITY;

    // Find max prediction in the batch
    for (int i = tid; i < num_classes; i += blockDim.x) {
        max_val = fmaxf(max_val, predictions[batch_idx * num_classes + i]);
    }
    max_val = warp_reduce_sum(max_val);

    // Compute log softmax for the target class
    float val = predictions[batch_idx * num_classes + targets[batch_idx]] - max_val;
    float log_sum = logf(warp_reduce_sum(expf(val)));

    // Write result
    if (tid == 0) {
        output[batch_idx] = log_sum;
    }
}

torch::Tensor cross_entropy_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = targets.size(0);
    int num_classes = predictions.size(1);
    torch::Tensor output = torch::empty(batch_size, predictions.options());

    dim3 grid(batch_size);
    dim3 block(num_classes);
    cross_entropy_loss_kernel<<<grid, block>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        output.data_ptr<float>(),
        batch_size,
        num_classes
    );

    return output;
}
"""

cpp_src = """
torch::Tensor cross_entropy_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return custom_ops.cross_entropy_loss_cuda(predictions, targets)