import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused KL divergence computation
source = """
#include <torch/extension.h>

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* output, int batch_size, int input_shape) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum_t = 0.0f;
    float sum_st = 0.0f;

    for (int i = threadIdx.x; i < input_shape; i += blockDim.x) {
        float p = predictions[batch_idx * input_shape + i];
        float t = targets[batch_idx * input_shape + i];

        sum_t += t;
        sum_st += t * logf(p);
    }

    __shared__ float s_sum_t, s_sum_st;
    s_sum_t = sum_t;
    s_sum_st = sum_st;

    __syncthreads();

    float kl = (s_sum_st - s_sum_t * logf(s_sum_t)) / s_sum_t;
    atomicAdd(output, kl);
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int input_shape = predictions.size(1);

    torch::Tensor output = torch::zeros({batch_size}, predictions.options());
    int block_size = 256;
    int grid_size = batch_size;

    kl_div_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_shape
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
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        return kl_div_extension.kl_div_cuda(predictions, targets)