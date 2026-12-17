import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + Add + ReLU CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_add_relu_kernel(const float* input, const float* weight, const float* bias, float* output, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[i * K + k] * weight[k * N + j];
    }
    sum += bias[j];
    output[idx] = fmaxf(sum, 0.0f);
}

torch::Tensor fused_gemm_add_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    const int block_size = 256;
    int num_blocks = (M * N + block_size - 1) / block_size;
    fused_gemm_add_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_add_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_add_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_add_relu_cuda(x, self.gemm.weight, self.bias)