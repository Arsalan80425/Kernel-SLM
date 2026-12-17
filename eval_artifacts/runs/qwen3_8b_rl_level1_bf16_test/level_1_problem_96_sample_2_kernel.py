import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused smooth L1 loss computation
source = """
#include <torch/extension.h>

__global__ void smooth_l1_loss_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    extern __shared__ float shared[];
    float sum = 0.0f;

    // Compute element-wise loss
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float diff = predictions[idx] - targets[idx];
        float loss = (diff < 1.0f) ? 0.5f * diff * diff : 0.5f * (torch::abs(diff) - 1.0f);
        sum += loss;
    }

    // Block-wide reduction to compute total sum
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] = sum + shared[threadIdx.x + stride];
        } else {
            shared[threadIdx.x] = sum;
        }
        __syncthreads();
        sum = shared[threadIdx.x];
    }

    // Write final result
    if (threadIdx.x == 0) {
        *output = sum / num_elements;
    }
}

torch::Tensor smooth_l1_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int num_elements = predictions.numel();
    auto output = torch::empty({}, predictions.options());
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    smooth_l1_loss_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor smooth_l1_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Compile and load the CUDA extension
smooth_l1_loss = load_inline(
    name='smooth_l1_loss',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['smooth_l1_loss_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return smooth_l1_loss.smooth_l1_loss_cuda(predictions, targets)