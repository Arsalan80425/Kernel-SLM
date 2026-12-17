import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear, scaling, and residual addition
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* weight, const float* bias, float scaling_factor, float* output, int B, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * M) return;

    int row = idx / M;
    int col = idx % M;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum += input[row * N + i] * weight[i * M + col];
    }

    float linear_output = sum + bias[col];
    float scaled_output = linear_output * scaling_factor;
    output[idx] = scaled_output + linear_output;
}

torch::Tensor fused_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int N = input.size(1);
    int M = weight.size(0);

    const int block_size = 256;
    int num_blocks = (B * M + block_size - 1) / block_size;

    fused_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        B, N, M
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_cuda(x, self.matmul.weight, self.matmul.bias, self.scaling_factor)