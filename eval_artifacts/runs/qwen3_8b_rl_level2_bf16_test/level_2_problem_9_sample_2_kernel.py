import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + element-wise operations
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float subtract_value,
    float multiply_value,
    float* output,
    int batch_size,
    int in_features,
    int out_features
) {
    const int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* input_row = input + batch_idx * in_features;
    const float* weight_row = weight + batch_idx * in_features;
    const float* bias_row = bias + batch_idx;

    const float* output_base = output + batch_idx * out_features;

    for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < in_features; ++k) {
            sum += input_row[k] * weight_row[k];
        }
        sum += bias_row[j];
        sum -= subtract_value;
        sum *= multiply_value;
        output_base[j] = fmaxf(sum, 0.0f);
    }
}

torch::Tensor fused_linear_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value,
    float multiply_value
) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) == weight.size(1), "Input features mismatch");
    TORCH_CHECK(bias.size(0) == weight.size(0), "Bias size mismatch");

    auto output = torch::empty_like(input);
    const int batch_size = input.size(0);
    const int in_features = input.size(1);
    const int out_features = weight.size(0);

    const int block_size = 256;
    const int grid_size = batch_size;

    fused_linear_relu_kernel<<<grid_size, block_size>>>(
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
torch::Tensor fused_linear_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value,
    float multiply_value
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_linear_relu_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.subtract_value,
            self.multiply_value
        )