import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, scaling, and addition
source = """
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(const float* input, const float* weight, const float* bias, float scaling_factor, float* output, int batch_size, int in_features, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int i = idx / out_features;
    int j = idx % out_features;

    float sum = 0.0f;
    for (int k = 0; k < in_features; ++k) {
        sum += input[i * in_features + k] * weight[k * out_features + j];
    }

    if (bias) sum += bias[j];

    sum *= scaling_factor;
    sum += input[i * in_features + j];  // Add original input value

    output[idx] = sum;
}

torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int total_elements = batch_size * out_features;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_matmul_scale_add_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_scale_add_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scaling_factor
        )