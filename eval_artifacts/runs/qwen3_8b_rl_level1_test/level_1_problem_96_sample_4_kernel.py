import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Smooth L1 loss computation
source = """
#include <torch/extension.h>

__global__ void smooth_l1_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float diff = predictions[idx] - targets[idx];
        float abs_diff = fabsf(diff);
        output[idx] = (abs_diff <= 1.0f) ? 0.5f * diff * diff : abs_diff - 0.5f;
    }
}

torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty_like(predictions);
    int num_elements = predictions.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    smooth_l1_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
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