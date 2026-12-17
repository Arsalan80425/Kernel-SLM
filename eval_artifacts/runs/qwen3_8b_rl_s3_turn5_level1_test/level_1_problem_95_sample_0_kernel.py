import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA kernel for cross entropy loss
source = """
#include <torch/extension.h>

__global__ void cross_entropy_loss_kernel(
    const float* predictions, const int* targets, float* output,
    int num_classes, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        int target = targets[idx];
        float max_val = -INFINITY;
        for (int i = 0; i < num_classes; ++i) {
            max_val = fmaxf(max_val, predictions[idx * num_classes + i]);
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < num_classes; ++i) {
            sum_exp += expf(predictions[idx * num_classes + i] - max_val);
        }
        float log_sum = logf(sum_exp) + max_val;
        output[idx] = -logf(expf(predictions[idx * num_classes + target] - max_val) / sum_exp);
    }
}

torch::Tensor cross_entropy_loss_cuda(torch::Tensor predictions, torch::Tensor targets, int num_classes) {
    int batch_size = predictions.size(0);
    auto output = torch::empty({batch_size}, predictions.options());
    
    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    
    cross_entropy_loss_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<int>(),
        output.data_ptr<float>(),
        num_classes,
        batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor cross_entropy_loss_cuda(torch::Tensor predictions, torch::Tensor targets, int num_classes);
"""

# Load the corrected CUDA extension
cross_entropy_loss = load_inline(
    name='cross_entropy_loss',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return cross_entropy_loss.cross_entropy_loss_cuda(predictions, targets, predictions.size(1))