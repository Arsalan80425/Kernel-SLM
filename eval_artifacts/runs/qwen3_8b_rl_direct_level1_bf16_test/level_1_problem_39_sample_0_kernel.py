import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for L2 normalization
source = """
#include <torch/extension.h>

__global__ void l2_norm_kernel(const float* input, float* output, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float sum = 0.0f;
        for (int i = 0; i < dim; ++i) {
            sum += input[idx * dim + i] * input[idx * dim + i];
        }
        float norm = sqrtf(sum);
        for (int i = 0; i < dim; ++i) {
            output[idx * dim + i] = input[idx * dim + i] / norm;
        }
    }
}

torch::Tensor l2_norm_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int dim = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    int num_blocks = (batch_size + block_size - 1) / block_size;
    l2_norm_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), batch_size, dim);
    return output;
}
"""

cpp_src = """
torch::Tensor l2_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l2_norm_extension = load_inline(
    name='l2_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l2_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2_norm_extension.l2_norm_cuda(x)