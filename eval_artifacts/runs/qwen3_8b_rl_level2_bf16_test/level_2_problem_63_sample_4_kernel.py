import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear, ReLU, and division
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_div_kernel(
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    float* __restrict__ output,
    int M,
    int K,
    int N,
    float divisor
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < M * N; i += stride) {
        const int m = i / N;
        const int n = i % N;

        float val = 0.0f;
        for (int k = 0; k < K; ++k) {
            val += x[m * K + k] * weight[k * N + n];
        }
        val += bias[n];
        val = fmaxf(0.0f, val);
        output[m * N + n] = val / divisor;
    }
}

torch::Tensor fused_linear_relu_div_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor
) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const int num_elements = M * N;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    fused_linear_relu_div_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        divisor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_relu_div_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float divisor);
"""

# Compile and load the CUDA extension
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