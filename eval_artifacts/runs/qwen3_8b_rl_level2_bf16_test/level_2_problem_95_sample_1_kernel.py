import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused activation functions
source = """
#include <torch/extension.h>

__global__ void fused_activations_kernel(const float* input, const float* add_value, float* output, int64_t batch_size, int64_t out_features) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int64_t feature_idx = idx % out_features;
    int64_t batch_idx = idx / out_features;

    float x = input[idx] + add_value[feature_idx];
    float s = 1.0f / (1.0f + expf(-x));
    x = s * x;
    x = tanhf(x);
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    x = fminf(fmaxf(gelu, -1.0f), 1.0f);
    output[idx] = x;
}

torch::Tensor fused_activations_cuda(torch::Tensor input, torch::Tensor add_value) {
    auto output = torch::empty_like(input);
    int64_t total_elements = input.numel();
    int64_t batch_size = input.size(0);
    int64_t out_features = input.size(1);

    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    fused_activations_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        add_value.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activations_cuda(torch::Tensor input, torch::Tensor add_value);
"""

# Load the CUDA extension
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
        self.add_value = nn.Parameter(torch.randn(add_value_shape))  # Maintain original parameter name

    def forward(self, x):
        x = self.matmul(x)
        return fused_activations.fused_activations_cuda(x, self.add_value)