import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cross_entropy loss
source = """
#include <torch/extension.h>

__global__ void cross_entropy_kernel(const float* predictions, const int* targets, float* output, int num_classes, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float max_val = -INFINITY;
    for (int i = 0; i < num_classes; ++i) {
        max_val = fmaxf(max_val, predictions[idx * num_classes + i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < num_classes; ++i) {
        float val = predictions[idx * num_classes + i] - max_val;
        sum += expf(val);
    }
    float log_sum = logf(sum);

    float loss = -logf(expf(predictions[idx * num_classes + targets[idx]] - max_val) / sum);
    output[idx] = loss;
}

torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int num_classes = predictions.size(1);
    torch::Tensor output = torch::empty(batch_size, predictions.options());

    const int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    cross_entropy_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        output.data_ptr<float>(),
        num_classes,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
cross_entropy_extension = load_inline(
    name='cross_entropy_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return cross_entropy_extension.cross_entropy_cuda(predictions, targets)