import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cross entropy loss
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void cross_entropy_kernel(const float* predictions, const int* targets, float* sum_log_probs, float* sum_target_logs, int batch_size, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        int target = targets[idx];
        float max_val = -INFINITY;
        for (int i = 0; i < num_classes; ++i) {
            int pos = idx * num_classes + i;
            float val = predictions[pos];
            if (val > max_val) {
                max_val = val;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < num_classes; ++i) {
            int pos = idx * num_classes + i;
            float val = predictions[pos] - max_val;
            float exp_val = expf(val);
            sum += exp_val;
        }
        float log_sum = logf(sum);
        float log_prob = -(log_sum - max_val);
        sum_log_probs[idx] = log_prob;
        sum_target_logs[idx] = (target >= 0 && target < num_classes) ? logf(1.0f) : 0.0f;
    }
}

torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int num_classes = predictions.size(1);
    auto sum_log_probs = torch::zeros(batch_size, predictions.options());
    auto sum_target_logs = torch::zeros(batch_size, predictions.options());
    
    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    
    cross_entropy_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        sum_log_probs.data_ptr<float>(),
        sum_target_logs.data_ptr<float>(),
        batch_size,
        num_classes
    );
    
    return (sum_log_probs - sum_target_logs).sum() / batch_size;
}
"""

cpp_src = """
torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Compile and load the CUDA extension
cross_entropy_cuda = load_inline(
    name='cross_entropy_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        return cross_entropy_cuda.cross_entropy_cuda(predictions, targets)