import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + ReLU + division
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_linear_relu_div_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int M,
    int K,
    int N,
    float divisor
) {
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int input_idx = row * K + k;
            int weight_idx = k * N + col;
            sum += input[input_idx] * weight[weight_idx];
        }
        sum += bias[col];
        float val = fmaxf(sum, 0.0f) / divisor;
        output[row * N + col] = val;
    }
}

torch::Tensor fused_linear_relu_div_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    const int block_size = 256;
    int grid_size = std::min(M, 1024);  // Limit grid size to 1024 blocks max

    fused_linear_relu_div_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, divisor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_relu_div_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_relu_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_linear_relu_div_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.divisor
        )