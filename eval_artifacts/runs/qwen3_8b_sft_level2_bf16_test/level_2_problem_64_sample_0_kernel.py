import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused leaky_relu and gelu operations
source = """
#include <torch/extension.h>

__global__ void fused_leaky_gelu_kernel(const float* input, float* output, float negative_slope, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        
        // First leaky_relu
        val = (val > 0) ? val : val * negative_slope;
        
        // Second leaky_relu
        val = (val > 0) ? val : val * negative_slope;
        
        // First GELU
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        val *= cdf;
        
        // Second GELU
        cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        val *= cdf;
        
        output[idx] = val;
    }
}

torch::Tensor fused_leaky_gelu_cuda(torch::Tensor input, float negative_slope) {
    torch::Tensor output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_leaky_gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), negative_slope, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_leaky_gelu_cuda(torch::Tensor input, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_leaky_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = self.linear(x)
        x = fused_ops.fused_leaky_gelu_cuda(x, 0.01)
        return x