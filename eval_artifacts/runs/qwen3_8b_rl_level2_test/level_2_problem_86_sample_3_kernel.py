import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + division + GELU
source = """
#include <torch/extension.h>

__global__ void linear_div_gelu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float divisor,
    float* output,
    int M,
    int K,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[i * K + k] * weight[k * N + j];
    }
    sum += bias[j];
    sum /= divisor;

    float gelu = sum * 0.5f * (1.0f + tanhf(0.7978845608f * (sum + 0.044715f * sum * sum * sum)));
    output[i * N + j] = gelu;
}

torch::Tensor linear_div_gelu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());
    
    int num_elements = M * N;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    linear_div_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        divisor,
        output.data_ptr<float>(),
        M,
        K,
        N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor linear_div_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor);
"""

# Compile and load the CUDA extension
linear_ops = load_inline(
    name='linear_ops',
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
        return linear_ops.linear_div_gelu_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.divisor
        )