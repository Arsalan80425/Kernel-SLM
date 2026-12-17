import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused min and subtract operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_min_subtract_kernel(const float* input, const float* constant, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = fminf(val, *constant);
        output[idx] = val - *constant;
    }
}

torch::Tensor fused_min_subtract_cuda(torch::Tensor input, torch::Tensor constant) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_min_subtract_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        constant.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_subtract_cuda(torch::Tensor input, torch::Tensor constant);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_subtract_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))

    def forward(self, x):
        x = self.linear(x)
        return fused_ops.fused_min_subtract_cuda(x, self.constant)