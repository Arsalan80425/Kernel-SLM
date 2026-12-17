import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for cross entropy loss
source = """
#include <torch/extension.h>

__global__ void cross_entropy_kernel(const float* predictions, const int* targets, float* output, int num_classes, int batch_size) {
    const int sample_idx = blockIdx.x;
    const int tid = threadIdx.x;
    
    if (sample_idx >= batch_size) return;
    
    const int classes_per_thread = (num_classes + blockDim.x - 1) / blockDim.x;
    const int start_class = tid * classes_per_thread;
    const int end_class = start_class + classes_per_thread;
    
    float max_val = -INFINITY;
    for (int c = start_class; c < end_class && c < num_classes; ++c) {
        const int idx = sample_idx * num_classes + c;
        const float val = predictions[idx];
        max_val = fmaxf(max_val, val);
    }
    
    float sum_exp = 0.0f;
    for (int c = start_class; c < end_class && c < num_classes; ++c) {
        const int idx = sample_idx * num_classes + c;
        sum_exp += expf(predictions[idx] - max_val);
    }
    
    const int target_class = targets[sample_idx];
    if (target_class >= num_classes) return;
    const int idx = sample_idx * num_classes + target_class;
    const float log_sum = -logf(sum_exp) + max_val;
    output[sample_idx] = logf(predictions[idx] - max_val) + log_sum;
}

torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets) {
    const int batch_size = predictions.size(0);
    const int num_classes = predictions.size(1);
    torch::Tensor output = torch::empty(batch_size, predictions.options());
    
    const int block_size = 1024;
    const int grid_size = batch_size;
    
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

# Compile and load the CUDA extension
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