import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear + subtract + multiply + ReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, float subtract_value, float multiply_value, float* output, int M, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.y; i < K; i += blockDim.y) {
        sum += input[row * K + i] * weight[i * K + row];
    }

    sum += bias[row];
    sum -= subtract_value;
    sum *= multiply_value;
    output[row] = fmaxf(sum, 0.0f);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value, float multiply_value) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty({M}, input.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    dim3 block(block_size, 16);
    dim3 grid(grid_size);

    fused_ops_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_value,
        multiply_value,
        output.data_ptr<float>(),
        M,
        K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value, float multiply_value);
"""

# Compile and load the CUDA extension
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
        return fused_ops.fused_ops_cuda(x, self.linear.weight, self.linear.bias, self.subtract_value, self.multiply_value)