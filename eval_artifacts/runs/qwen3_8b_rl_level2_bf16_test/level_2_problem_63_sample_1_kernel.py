import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused linear+ReLU+div
source = """
#include <torch/extension.h>

__global__ void linear_relu_div_kernel(const float* weight, const float* bias, const float* input, float divisor, float* output,
                                       int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int row = idx / N;
    int col = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[row * K + k] * weight[k * N + col];
    }
    sum += bias[col];

    output[idx] = fmaxf(sum, 0.0f) / divisor;
}

torch::Tensor linear_relu_div_cuda(torch::Tensor weight, torch::Tensor bias, torch::Tensor input, float divisor) {
    auto output = torch::empty_like(input);
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    const int block_size = 256;
    int num_blocks = (M * N + block_size - 1) / block_size;

    linear_relu_div_kernel<<<num_blocks, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        divisor,
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor linear_relu_div_cuda(torch::Tensor weight, torch::Tensor bias, torch::Tensor input, float divisor);
"""

# Compile and load the CUDA extension
linear_relu_div = load_inline(
    name='linear_relu_div',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_relu_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        return linear_relu_div.linear_relu_div_cuda(
            self.linear.weight, 
            self.linear.bias, 
            x, 
            self.divisor
        )