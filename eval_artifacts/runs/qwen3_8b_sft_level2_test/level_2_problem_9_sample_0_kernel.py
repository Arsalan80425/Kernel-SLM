import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + sub + mul + relu
source = """
#include <torch/extension.h>

__global__ void fused_linear_sub_mul_relu_kernel(const float* input, const float* weight, const float* bias, float subtract_value, float multiply_value, float* output, int batch_size, int in_features, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int i = idx / out_features;
    int j = idx % out_features;

    float sum = 0.0f;
    for (int k = 0; k < in_features; ++k) {
        sum += input[i * in_features + k] * weight[k * out_features + j];
    }
    sum += bias[j];

    float val = (sum - subtract_value) * multiply_value;
    output[idx] = val > 0.0f ? val : 0.0f;
}

torch::Tensor fused_linear_sub_mul_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value, float multiply_value) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    const int block_size = 256;
    int num_blocks = (batch_size * out_features + block_size - 1) / block_size;

    fused_linear_sub_mul_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_value,
        multiply_value,
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_sub_mul_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value, float multiply_value);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_sub_mul_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_linear_sub_mul_relu_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.subtract_value,
            self.multiply_value
        )