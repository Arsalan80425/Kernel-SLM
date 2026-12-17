import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for cross entropy loss
source = """
#include <torch/extension.h>

__global__ void cross_entropy_loss_kernel(const float* predictions, const int* targets, float* output, int batch_size, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int target = targets[idx];
    float max_val = -INFINITY;

    // Find the maximum value in the row
    for (int i = 0; i < num_classes; ++i) {
        int j = idx * num_classes + i;
        float val = predictions[j];
        max_val = fmaxf(max_val, val);
    }

    // Compute loss for the target class
    int target_index = idx * num_classes + target;
    float loss = max_val - predictions[target_index];
    output[idx] = loss;
}

torch::Tensor cross_entropy_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int num_classes = predictions.size(1);
    torch::Tensor output = torch::empty(batch_size, predictions.options());

    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;

    cross_entropy_loss_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        output.data_ptr<float>(),
        batch_size,
        num_classes
    );

    return output;
}
"""

cpp_src = """
torch::Tensor cross_entropy_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
cross_entropy_extension = load_inline(
    name='cross_entropy_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return cross_entropy_extension.cross_entropy_loss_cuda(predictions, targets)