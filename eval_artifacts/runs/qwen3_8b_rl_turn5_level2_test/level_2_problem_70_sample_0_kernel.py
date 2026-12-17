import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM + sigmoid + scaling + addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void scaled_sigmoid_add_kernel(const float* input, float* output, float scaling_factor, int batch_size, int input_size, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * hidden_size) return;

    int batch = idx / hidden_size;
    int h = idx % hidden_size;

    float x = input[batch * input_size + h];
    float sigmoid_x = 1.0f / (1.0f + expf(-x));
    output[idx] = sigmoid_x * scaling_factor + x;
}

torch::Tensor scaled_sigmoid_add_cuda(torch::Tensor input, float scaling_factor) {
    auto output = torch::empty_like(input);
    int64_t num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    scaled_sigmoid_add_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scaling_factor,
        input.size(0),
        input.size(1),
        input.size(1)
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor scaled_sigmoid_add_cuda(torch::Tensor input, float scaling_factor);
"""

# Compile and load the CUDA extension
scaled_ops = load_inline(
    name='scaled_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_sigmoid_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return scaled_ops.scaled_sigmoid_add_cuda(self.gemm(x), self.scaling_factor)