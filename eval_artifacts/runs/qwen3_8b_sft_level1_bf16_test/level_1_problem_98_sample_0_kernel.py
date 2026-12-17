import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused KL divergence calculation
source = """
#include <torch/extension.h>

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    float sum_log_pred = 0.0f;
    float sum_log_pred_target = 0.0f;

    for (int i = tid; i < num_elements; i += stride) {
        float log_pred = predictions[batch_idx * num_elements + i];
        float target = targets[batch_idx * num_elements + i];
        sum_log_pred += log_pred * target;
        sum_log_pred_target += log_pred * target;
    }

    __shared__ float s_sum_log_pred[256];
    __shared__ float s_sum_log_pred_target[256];

    s_sum_log_pred[tid] = sum_log_pred;
    s_sum_log_pred_target[tid] = sum_log_pred_target;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum_log_pred[tid] += s_sum_log_pred[tid + s];
            s_sum_log_pred_target[tid] += s_sum_log_pred_target[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float log_pred_sum = s_sum_log_pred[0];
        float log_pred_target_sum = s_sum_log_pred_target[0];
        float kl = log_pred_sum - log_pred_target_sum;
        output[batch_idx] = kl;
    }
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int num_elements = predictions.size(1);

    auto output = torch::empty(batch_size, predictions.options());

    int block_size = 256;
    int grid_size = batch_size;

    kl_div_kernel<<<grid_size, block_size>>>(
        predictions.contiguous().data_ptr<float>(),
        targets.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
kl_div_extension = load_inline(
    name='kl_div_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['kl_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return kl_div_extension.kl_div_cuda(predictions, targets)