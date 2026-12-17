import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, division, and GELU operations
source = """
#include <torch/extension.h>

__global__ void linear_div_gelu_kernel(const float* input, const float* weight, const float* bias, float divisor, float* output, int batch_size, int input_size, int output_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * output_size;
    if (idx >= total_elements) return;

    int row = idx / output_size;
    int col = idx % output_size;

    float sum = 0.0f;
    for (int i = 0; i < input_size; ++i) {
        sum += input[row * input_size + i] * weight[i * output_size + col];
    }
    sum += bias[col];
    sum /= divisor;

    float gelu = sum * 0.5f * (1.0f + tanhf(0.7978845608f * (sum + 0.044715f * sum * sum * sum)));
    output[idx] = gelu;
}

torch::Tensor linear_div_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int output_size = weight.size(0);

    auto output = torch::empty({batch_size, output_size}, input.options());

    int total_elements = batch_size * output_size;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    linear_div_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        divisor,
        output.data_ptr<float>(),
        batch_size,
        input_size,
        output_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor linear_div_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor);
"""

# Compile and load the CUDA extension
linear_div_gelu = load_inline(
    name='linear_div_gelu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_div_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.divisor = divisor

    def forward(self, x):
        return linear_div_gelu.linear_div_gelu_cuda(
            x, self.linear.weight, self.linear.bias, self.divisor
        )