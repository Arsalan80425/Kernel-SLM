import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Hinge Loss
source = """
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float product = predictions[idx] * targets[idx];
        output[idx] = fmaxf(1.0f - product, 0.0f);
    }
}

torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty_like(predictions);
    int num_elements = predictions.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    hinge_loss_kernel<<<num_blocks, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output.sum() / num_elements;
}
"""

cpp_src = """
torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
hinge_loss_ext = load_inline(
    name='hinge_loss_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hinge_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return hinge_loss_ext.hinge_loss_cuda(predictions, targets)