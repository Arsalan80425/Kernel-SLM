import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused KL divergence CUDA kernel
source = """
#include <torch/extension.h>

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* output, int batch_size, int N) {
    int batch_idx = blockIdx.x / N;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    for (int i = tid; i < N; i += stride) {
        float p = predictions[batch_idx * N + i];
        float t = targets[batch_idx * N + i];
        if (p > 0.0f && t > 0.0f) {
            output[batch_idx] += (p * logf(p / t) - p);
        }
    }
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int N = predictions.size(1);
    torch::Tensor output = torch::zeros(batch_size, predictions.options());

    int block_size = 256;
    int grid_size = batch_size * (N + block_size - 1) / block_size;

    kl_div_kernel<<<grid_size, block_size>>>(
        predictions.contiguous().data_ptr<float>(),
        targets.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        N
    );

    return output.mean();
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