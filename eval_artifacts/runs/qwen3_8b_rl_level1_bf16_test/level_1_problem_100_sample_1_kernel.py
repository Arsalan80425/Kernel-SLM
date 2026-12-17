import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Hinge Loss kernel
source = """
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const int* targets, int batch_size, int num_classes, float* sum, int* count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * num_classes) return;

    int i = idx / num_classes;
    int target_class = idx % num_classes;

    if (i >= batch_size || target_class >= num_classes) return;

    float val = 1.0f - predictions[idx] * targets[i];
    val = fmaxf(0.0f, val);

    atomicAdd(sum, val);
    atomicAdd(count, 1);
}

torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int num_classes = predictions.size(1);
    auto targets_int = targets.to(torch::kInt32);

    float sum_val = 0.0f;
    int count_val = 0;

    const int block_size = 256;
    int num_blocks = (batch_size * num_classes + block_size - 1) / block_size;

    hinge_loss_kernel<<<num_blocks, block_size>>>(
        predictions.data_ptr<float>(),
        targets_int.data_ptr<int32_t>(),
        batch_size,
        num_classes,
        &sum_val,
        &count_val
    );

    float mean_loss = count_val > 0 ? sum_val / count_val : 0.0f;
    return torch::Tensor({mean_loss});
}
"""

cpp_src = """
torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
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