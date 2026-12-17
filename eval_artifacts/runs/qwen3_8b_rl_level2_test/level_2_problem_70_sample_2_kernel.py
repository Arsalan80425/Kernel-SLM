import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + Sigmoid + Scale + Add
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, float scaling_factor, float* output, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int input_idx = m * K + k;
        float val = input[input_idx];
        sum += val * weight[k * N + n] * bias[n];
    }

    float sigmoid_val = 1.0f / (1.0f + expf(-sum));
    output[idx] = sigmoid_val * scaling_factor + sum;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());
    int total_elements = M * N;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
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
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.gemm.weight, self.gemm.bias, self.scaling_factor)