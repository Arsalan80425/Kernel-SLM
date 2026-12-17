import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused activation kernel for CUDA
source = """
#include <torch/extension.h>

__global__ void fused_activations_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        
        // LogSumExp (approximate using max and exp sum)
        float max_val = -INFINITY;
        for(int i=0; i<32; i++) {
            int offset = idx + i * blockDim.x * gridDim.x;
            if(offset < num_elements) {
                max_val = fmaxf(max_val, input[offset]);
            }
        }
        float sum = 0.0f;
        for(int i=0; i<32; i++) {
            int offset = idx + i * blockDim.x * gridDim.x;
            if(offset < num_elements) {
                sum += expf(input[offset] - max_val);
            }
        }
        val = logf(max_val) + logf(sum);
        
        // Leaky ReLU (0.01 slope)
        val = fmaxf(val, 0.01f * val);
        val = fmaxf(val, 0.01f * val);
        
        // GELU (tanh approximation)
        val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        
        output[idx] = val;
    }
}

torch::Tensor fused_activations_cuda(torch::Tensor input) {
    torch::Tensor output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activations_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activations_cuda(torch::Tensor input);
"""

# Load CUDA extension
fused_activations = load_inline(
    name='fused_activations',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activations_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = self.linear(x)
        return fused_activations.fused_activations_cuda(x)