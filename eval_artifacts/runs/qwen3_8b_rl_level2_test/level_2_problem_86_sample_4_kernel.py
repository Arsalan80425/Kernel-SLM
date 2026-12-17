import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused CUDA kernel for linear + div + GELU
source = """
#include <torch/extension.h>

__global__ void fused_linear_div_gelu_kernel(const float* input, const float* weight, const float* bias, float divisor, float* output, int input_size, int output_size) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= input_size) return;

    int stride = 256;  // Process 256 elements per thread
    int elements = (output_size + stride - 1) / stride;

    for (int i = 0; i < elements; ++i) {
        int start = i * stride;
        int end = min(start + stride, output_size);

        for (int j = start; j < end; ++j) {
            int idx_in = row * input_size + j;
            int idx_out = row * output_size + j;

            float val = input[idx_in] * weight[j] + bias[j];
            val /= divisor;

            // GELU approximation: 0.5 * x * (1.0 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
            float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

            output[idx_out] = gelu;
        }
    }
}

torch::Tensor fused_linear_div_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor) {
    auto output = torch::empty_like(input);
    int input_size = input.size(1);
    int output_size = input.size(1);
    int batch_size = input.size(0);

    int block_size = 256;
    int grid_size = (input_size + block_size - 1) / block_size;

    fused_linear_div_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        divisor,
        output.data_ptr<float>(),
        input_size,
        output_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_div_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_div_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_linear_div_gelu_cuda(x, self.linear.weight, self.linear.bias, self.divisor)