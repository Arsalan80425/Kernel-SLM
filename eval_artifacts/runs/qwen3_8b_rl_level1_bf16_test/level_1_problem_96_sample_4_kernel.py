import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused smooth L1 loss
source = """
#include <torch/extension.h>

__global__ void smooth_l1_loss_kernel(const float* predictions, const float* targets, float* output, int num_elements, float beta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const float diff = predictions[idx] - targets[idx];
        const float abs_diff = fabsf(diff);
        float loss;
        if (abs_diff <= beta) {
            loss = 0.5f * diff * diff / beta;
        } else {
            loss = abs_diff - 0.5f * beta;
        }
        output[idx] = loss;
    }
}

torch::Tensor smooth_l1_loss_cuda(torch::Tensor predictions, torch::Tensor targets, float beta) {
    const int num_elements = predictions.numel();
    auto output = torch::empty_like(predictions);
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    smooth_l1_loss_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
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
smooth_l1_loss_cuda = load_inline(
    name='smooth_l1_loss_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['smooth_l1_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return smooth_l1_loss_cuda.smooth_l1_loss_cuda(predictions, targets, 1.0)