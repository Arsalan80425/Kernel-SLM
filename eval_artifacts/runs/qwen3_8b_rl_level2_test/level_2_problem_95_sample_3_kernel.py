import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + activation operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* x, const float* weight, const float* bias, const float* add_value,
                                 float* output, int batch_size, int in_features, int out_features) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    float sum = 0.0f;

    // Compute linear transformation (matmul + add_value)
    for (int i = tid; i < in_features; i += blockDim.x) {
        sum += x[row * in_features + i] * weight[i * out_features + tid];
    }

    // Apply add_value and initial activation sequence
    float val = sum + add_value[tid];
    val = val * (1.0f / (1.0f + expf(-val)));  // Swish
    val = tanhf(val);  // Tanh
    val = 0.5f * val * (1.0f + erf(val));  // GELU
    val = fminf(fmaxf(val, -1.0f), 1.0f);    // Hardtanh

    output[row * out_features + tid] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor add_value) {
    const int batch_size = x.size(0);
    const int in_features = x.size(1);
    const int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, x.options());

    const int block_size = 256;
    const int grid_size = batch_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        x.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        add_value.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_features, out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor add_value);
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
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, self.matmul.weight, self.matmul.bias, self.add_value
        )