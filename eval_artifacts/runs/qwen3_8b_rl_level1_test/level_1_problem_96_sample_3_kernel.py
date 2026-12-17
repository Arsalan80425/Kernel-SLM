import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Smooth L1 Loss
source = """
#include <torch/extension.h>

__global__ void smooth_l1_kernel(const float* predictions, const float* targets, float* loss, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float diff = predictions[idx] - targets[idx];
        float abs_diff = fabsf(diff);
        float loss_val;
        if (abs_diff <= 1.0f) {
            loss_val = 0.5f * (diff * diff);
        } else {
            loss_val = abs_diff - 0.5f;
        }
        loss[idx] = loss_val;
    }
}

torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int num_elements = predictions.numel();
    torch::Tensor loss = torch::empty_like(predictions);
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    smooth_l1_kernel<<<grid_size, block_size>>>(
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

# Load the CUDA extension
smooth_l1_extension = load_inline(
    name='smooth_l1_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['smooth_l1_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        return smooth_l1_extension.smooth_l1_cuda(predictions, targets)