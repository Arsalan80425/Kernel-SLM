import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused activation kernel
source = """
#include <torch/extension.h>

__global__ void fused_activations_kernel(const float* input, const float* add_value, float* output, int num_elements, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int feature_idx = idx % out_features;
        float val = input[idx] + add_value[feature_idx];
        
        // Swish (x * sigmoid(x))
        val = val / (1.0f + expf(-val)) * val;
        
        // Tanh
        val = tanhf(val);
        
        // GELU
        val = 0.5f * val * (1.0f + erff(val));
        
        // Hardtanh
        val = fminf(fmaxf(val, -1.0f), 1.0f);
        
        output[idx] = val;
    }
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

# Load CUDA extension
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
        self.add_value = nn.Parameter(torch.randn(add_value_shape))  # Maintain parameter for state dict compatibility

    def forward(self, x):
        x = self.matmul(x)
        return fused_activations.fused_activations_cuda(x, self.add_value)