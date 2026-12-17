import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Swish + scaling
source = """
#include <torch/extension.h>

__global__ void swish_scale_kernel(const float* input, float* output, float scaling_factor, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float swish = x * (1.0f / (1.0f + expf(-x)));
        output[idx] = swish * scaling_factor;
    }
}

torch::Tensor swish_scale_cuda(torch::Tensor input, float scaling_factor) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    swish_scale_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scaling_factor, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor swish_scale_cuda(torch::Tensor input, float scaling_factor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['swish_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.swish_scale_cuda(self.matmul(x), self.scaling_factor)