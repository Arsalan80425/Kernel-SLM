import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused cross-entropy kernel and reduction wrapper
source = """
#include <torch/extension.h>

__global__ void cross_entropy_kernel(const float *logits, const int *targets, float *output, int num_samples, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        int target = targets[idx];
        float max_val = -INFINITY;
        for (int i = 0; i < num_classes; ++i) {
            max_val = fmaxf(max_val, logits[idx * num_classes + i]);
        }
        float sum = 0.0f;
        for (int i = 0; i < num_classes; ++i) {
            sum += expf(logits[idx * num_classes + i] - max_val);
        }
        float log_sum = logf(sum);
        float loss = log_sum - (max_val - logf(num_classes));
        output[idx] = loss;
    }
}

torch::Tensor cross_entropy_cuda(torch::Tensor logits, torch::Tensor targets) {
    int num_samples = logits.size(0);
    int num_classes = logits.size(1);
    torch::Tensor output = torch::empty(num_samples, logits.options());
    int block_size = 256;
    int grid_size = (num_samples + block_size - 1) / block_size;
    cross_entropy_kernel<<<grid_size, block_size>>>(
        logits.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        output.data_ptr<float>(),
        num_samples,
        num_classes
    );
    return output;
}
"""

cpp_src = """
torch::Tensor cross_entropy_cuda(torch::Tensor logits, torch::Tensor targets);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_ops.cross_entropy_cuda(predictions, targets)