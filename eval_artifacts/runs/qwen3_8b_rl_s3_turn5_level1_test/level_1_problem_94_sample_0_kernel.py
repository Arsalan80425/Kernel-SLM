import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused MSE kernel
source = """
#include <torch/extension.h>

__global__ void fused_mse_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float diff = predictions[idx] - targets[idx];
        output[idx] = diff * diff;
    }
}

torch::Tensor fused_mse_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty_like(predictions);
    int num_elements = predictions.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_mse_kernel<<<grid_size, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_mse_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
fused_mse = load_inline(
    name='fused_mse',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_mse_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_mse.fused_mse_cuda(predictions, targets).mean()