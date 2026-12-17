import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused activation functions
source = """
#include <torch/extension.h>

__global__ void fused_activations_kernel(const float* input, const float* add_value, float* output, int num_elements, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float x = input[idx];
    float add_val = add_value[idx % out_features];
    x += add_val;

    // Swish: x * sigmoid(x)
    float sig = 1.0f / (1.0f + expf(-x));
    x = sig * x;

    // Tanh
    x = tanhf(x);

    // GELU approximation
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    x = gelu;

    // Hardtanh [-1, 1]
    x = fmaxf(-1.0f, fminf(x, 1.0f));

    output[idx] = x;
}

torch::Tensor fused_activations_cuda(torch::Tensor input, torch::Tensor add_value) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int out_features = add_value.size(0);
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_activations_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        add_value.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        out_features
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activations_cuda(torch::Tensor input, torch::Tensor add_value);
"""

# Compile and load the CUDA extension
fused_activations = load_inline(
    name='fused_activations',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activations_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, add_value_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x):
        x = self.matmul(x)
        return fused_activations.fused_activations_cuda(x, self.add_value)