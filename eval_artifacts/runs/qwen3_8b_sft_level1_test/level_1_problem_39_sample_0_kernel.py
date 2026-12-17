import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L2 normalization
source = """
#include <torch/extension.h>

__global__ void l2_norm_kernel(const float* input, float* output, int batch_size, int dim) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch_size) return;

    float sum = 0.0f;
    for(int i=0; i<dim; ++i) {
        sum += input[row*dim + i] * input[row*dim + i];
    }

    float norm = sqrtf(sum);
    if(norm > 0.0f) {
        for(int i=0; i<dim; ++i) {
            output[row*dim + i] = input[row*dim + i] / norm;
        }
    } else {
        for(int i=0; i<dim; ++i) {
            output[row*dim + i] = 0.0f;
        }
    }
}

torch::Tensor l2_norm_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int dim = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    l2_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), batch_size, dim);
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