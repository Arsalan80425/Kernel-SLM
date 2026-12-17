import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused min and subtraction
source = """
#include <torch/extension.h>

__global__ void fused_min_sub_kernel(const float* input, const float* constant, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        float min_val = fminf(val, *constant);
        output[idx] = min_val - *constant;
    }
}

torch::Tensor fused_min_sub_cuda(torch::Tensor input, torch::Tensor constant) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    fused_min_sub_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), constant.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_sub_cuda(torch::Tensor input, torch::Tensor constant);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_sub_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))

    def forward(self, x):
        x = self.linear(x)
        x = fused_ops.fused_min_sub_cuda(x, self.constant)
        return x