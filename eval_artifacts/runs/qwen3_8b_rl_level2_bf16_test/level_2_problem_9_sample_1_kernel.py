import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, subtract, multiply, and ReLU
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, float subtract_val, float multiply_val, float* output, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = threadIdx.y; k < K; k += blockDim.y) {
        sum += input[row * K + k] * weight[k * N + row];
    }

    sum += bias[row];
    sum -= subtract_val;
    sum *= multiply_val;
    output[row] = fmaxf(sum, 0.0f);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_val, float multiply_val) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M}, input.options());

    dim3 block(256, 32);
    dim3 grid((M + block.x - 1) / block.x);

    fused_ops_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_val,
        multiply_val,
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_val, float multiply_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.subtract_value,
            self.multiply_value
        )