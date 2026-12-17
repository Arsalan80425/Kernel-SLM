import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for cross entropy loss
source = """
#include <torch/extension.h>

__global__ void cross_entropy_kernel(const float* predictions, const int* targets, float* output, int batch_size, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        int target = targets[idx];
        float max_val = -INFINITY;
        for (int i = 0; i < num_classes; ++i) {
            max_val = fmaxf(max_val, predictions[idx * num_classes + i]);
        }
        float sum = 0.0f;
        for (int i = 0; i < num_classes; ++i) {
            sum += expf(predictions[idx * num_classes + i] - max_val);
        }
        float log_sum = logf(sum);
        float loss = -logf(expf(predictions[idx * num_classes + target] - max_val) / sum);
        output[idx] = loss;
    }
}

torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int num_classes = predictions.size(1);
    torch::Tensor output = torch::empty(batch_size, predictions.options());

    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;

    cross_entropy_kernel<<<grid_size, block_size>>>(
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
torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
cross_entropy_ext = load_inline(
    name='cross_entropy_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return cross_entropy_ext.cross_entropy_cuda(predictions, targets)