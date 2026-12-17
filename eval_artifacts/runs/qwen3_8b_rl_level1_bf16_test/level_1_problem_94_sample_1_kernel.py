import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MSE computation
source = """
#include <torch/extension.h>

__global__ void mse_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float diff = predictions[idx] - targets[idx];
        output[idx] = diff * diff;
    }
}

torch::Tensor mse_forward_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::zeros_like(predictions);
    int num_elements = predictions.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mse_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor mse_forward_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Compile and load the CUDA extension
fused_mse = load_inline(
    name='fused_mse',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mse_forward_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_mse.mse_forward_cuda(predictions, targets).mean()