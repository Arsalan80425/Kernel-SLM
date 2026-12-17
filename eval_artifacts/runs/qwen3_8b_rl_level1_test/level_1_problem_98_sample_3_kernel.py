import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused KL divergence computation
source = """
#include <torch/extension.h>

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* output, 
                             int batch_size, int num_elements) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum1 = 0.0f;
    float sum2 = 0.0f;

    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        float p = predictions[batch_idx * num_elements + i];
        float t = targets[batch_idx * num_elements + i];
        
        if (p > 0.0f && t > 0.0f) {
            float log_p = logf(p);
            sum1 += log_p * t;
            sum2 += t * logf(t);
        }
    }

    __shared__ float s_sum1, s_sum2;
    s_sum1 = sum1;
    s_sum2 = sum2;
    __syncthreads();

    float batch_kl = (s_sum1 - s_sum2) / num_elements;
    output[batch_idx] = batch_kl;
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int num_elements = predictions.size(1);
    torch::Tensor output = torch::empty(batch_size, predictions.options());

    int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(block_size);

    kl_div_kernel<<<grid, block>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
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