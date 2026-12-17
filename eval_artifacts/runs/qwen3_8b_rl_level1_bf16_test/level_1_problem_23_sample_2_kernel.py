import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for softmax kernel
source = """
#include <torch/extension.h>

__global__ void softmax_kernel(const float* input, float* output, int batch_size, int num_features) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
        max_val = fmaxf(max_val, input[row * num_features + i]);
    }
    __shared__ float shared_max;
    shared_max = max_val;
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
        sum += expf(input[row * num_features + i] - shared_max);
    }
    __shared__ float shared_sum;
    shared_sum = sum;
    __syncthreads();

    float inv_sum = 1.0f / shared_sum;
    for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
        output[row * num_features + i] = expf(input[row * num_features + i] - shared_max) * inv_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int num_features = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    softmax_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        num_features
    );
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
softmax_cuda = load_inline(
    name='softmax_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_cuda.softmax_cuda(x)