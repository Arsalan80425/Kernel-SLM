import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused hinge loss computation
source = """
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* output, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float product = predictions[idx] * targets[idx];
        float loss = fmaxf(0.0f, 1.0f - product);
        output[idx] = loss;
    }
}

torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    auto output = torch::empty_like(predictions);
    
    int block_size = 256;
    int num_blocks = (batch_size + block_size - 1) / block_size;
    
    hinge_loss_kernel<<<num_blocks, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size
    );
    
    return output.sum() / batch_size;
}
"""

cpp_src = """
torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Compile and load the CUDA extension
hinge_loss_cuda = load_inline(
    name='hinge_loss_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hinge_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return hinge_loss_cuda.hinge_loss_cuda(predictions, targets)