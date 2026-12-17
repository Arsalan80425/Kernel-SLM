import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for Frobenius norm and division
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void frobenius_norm_kernel(const float* input, float* sum_sq, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float val = input[idx];
        atomicAdd(sum_sq, val * val);
    }
}

__global__ void divide_kernel(const float* input, float* output, float norm, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        output[idx] = input[idx] / norm;
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto sum_sq = torch::zeros({}, input.options().dtype(torch::kFloat32));
    int total_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    frobenius_norm_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), sum_sq.data_ptr<float>(), total_elements);
    
    float norm = sqrt(sum_sq.item<float>());
    auto output = torch::empty_like(input);
    num_blocks = (total_elements + block_size - 1) / block_size;
    divide_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), norm, total_elements);
    
    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm_extension = load_inline(
    name='frobenius_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return frobenius_norm_extension.frobenius_norm_cuda(x)