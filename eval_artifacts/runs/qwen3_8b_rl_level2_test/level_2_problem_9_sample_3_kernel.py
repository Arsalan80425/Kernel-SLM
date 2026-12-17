import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused linear + element-wise operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_linear_act_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float subtract_val,
    float multiply_val,
    float* output,
    int M,
    int K,
    int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[row * K + k] * weight[k * N + col];
    }
    sum += bias[col];

    float val = sum - subtract_val;
    val *= multiply_val;
    output[row * N + col] = fmaxf(val, 0.0f);
}

torch::Tensor fused_linear_act_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_val,
    float multiply_val
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 16;
    int grid_rows = (M + block_size - 1) / block_size;
    int grid_cols = (N + block_size - 1) / block_size;

    fused_linear_act_kernel<<<grid_rows, block_size, block_size * sizeof(float)>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_val,
        multiply_val,
        output.data_ptr<float>(),
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_act_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_val, float multiply_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_act_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_linear_act_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.subtract_value,
            self.multiply_value
        )