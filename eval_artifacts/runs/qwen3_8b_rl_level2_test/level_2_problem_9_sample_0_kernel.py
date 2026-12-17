import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + subtract + multiply + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* weight, const float* bias, float subtract_val, float multiply_val, float* output, int in_features, int out_features, int batch_size) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    int total_elements = batch_size * out_features;
    if (row >= total_elements) return;

    int batch_idx = row / out_features;
    int feature_idx = row % out_features;

    float sum = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        sum += input[batch_idx * in_features + i] * weight[i * out_features + feature_idx];
    }
    sum += bias[feature_idx];

    float val = (sum - subtract_val) * multiply_val;
    output[row] = fmaxf(val, 0.0f);
}

torch::Tensor fused_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_val, float multiply_val) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int total_elements = batch_size * out_features;
    const int block_size = 256;
    fused_kernel<<<total_elements / block_size + 1, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_val,
        multiply_val,
        output.data_ptr<float>(),
        in_features,
        out_features,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_val, float multiply_val);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_cuda(x, self.linear.weight, self.linear.bias, self.subtract_value, self.multiply_value)