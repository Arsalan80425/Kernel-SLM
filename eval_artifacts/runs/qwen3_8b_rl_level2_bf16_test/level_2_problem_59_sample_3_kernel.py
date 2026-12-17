import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, Swish, and scaling
source = """
#include <torch/extension.h>

__global__ void linear_swish_scale_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float scaling,
    float* __restrict__ output,
    int batch_size,
    int in_features,
    int out_features
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = batch_size * out_features;
    if (idx >= total_elements) return;

    const int b = idx / out_features;
    const int f = idx % out_features;

    float sum = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        sum += input[b * in_features + i] * weight[i * out_features + f];
    }
    sum += bias[f];

    const float swish = sum * (1.0f / (1.0f + expf(-sum)));
    output[idx] = swish * scaling;
}

torch::Tensor linear_swish_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling
) {
    const int batch_size = input.size(0);
    const int in_features = input.size(1);
    const int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    const int total_elements = batch_size * out_features;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    linear_swish_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling,
        output.mutable_data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor linear_swish_scale_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling);
"""

# Load the CUDA extension
linear_swish_scale = load_inline(
    name='linear_swish_scale',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_swish_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return linear_swish_scale.linear_swish_scale_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scaling_factor
        )