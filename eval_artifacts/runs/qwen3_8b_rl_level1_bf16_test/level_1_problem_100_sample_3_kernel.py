import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Hinge Loss computation
source = """
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = 1.0f - predictions[idx] * targets[idx];
        val = fmaxf(0.0f, val);
        atomicAdd(output, val);
    }
}

torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    TORCH_CHECK(predictions.dim() == 1, "Predictions must be 1D");
    TORCH_CHECK(targets.dim() == 1, "Targets must be 1D");
    TORCH_CHECK(predictions.numel() == targets.numel(), "Shapes must match");

    int num_elements = predictions.numel();
    auto output = torch::zeros({}, predictions.options());

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    hinge_loss_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );

    output = output / num_elements;
    return output;
}
"""

cpp_src = """
torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Compile and load the CUDA extension
hinge_loss_extension = load_inline(
    name='hinge_loss_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hinge_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return hinge_loss_extension.hinge_loss_cuda(predictions, targets)