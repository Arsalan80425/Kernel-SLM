import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* matmul_out, const float* add_value, float* output, int batch_size, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int batch_idx = idx / out_features;
    int feature_idx = idx % out_features;

    float val = matmul_out[idx] + add_value[feature_idx];
    
    // Swish (x * sigmoid(x))
    float swish = val * (1.0f / (1.0f + expf(-val)));
    
    // Tanh
    float tanh_val = tanhf(swish);
    
    // GELU approximation using tanh
    float gelu = tanh_val * 0.5f * (1.0f + erff(tanh_val * 0.7978845608f));
    
    // Hardtanh [-1, 1]
    output[idx] = fminf(fmaxf(gelu, -1.0f), 1.0f);
}

torch::Tensor fused_ops_cuda(torch::Tensor matmul_out, torch::Tensor add_value) {
    auto output = torch::empty_like(matmul_out);
    int batch_size = matmul_out.size(0);
    int out_features = matmul_out.size(1);
    
    int total_elements = batch_size * out_features;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        matmul_out.data_ptr<float>(),
        add_value.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor matmul_out, torch::Tensor add_value);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, add_value_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))  # Maintain parameter name

    def forward(self, x):
        x = self.matmul(x)
        return fused_ops.fused_ops_cuda(x, self.add_value)