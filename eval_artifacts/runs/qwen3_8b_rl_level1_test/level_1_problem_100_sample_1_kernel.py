import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused hinge loss CUDA kernel
source = """
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = predictions[idx] * targets[idx];
        output[idx] = fmaxf(0.0f, 1.0f - val);
    }
}

torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty_like(predictions);
    int num_elements = predictions.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    hinge_loss_kernel<<<num_blocks, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hinge_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_ops.hinge_loss_cuda(predictions, targets).mean()