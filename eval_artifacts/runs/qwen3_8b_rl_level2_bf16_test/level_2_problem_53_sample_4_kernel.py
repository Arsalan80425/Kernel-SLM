import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, hardtanh, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, float scaling_factor, float min_val, float max_val, float* output, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[m * K + k] * weight[k * N + n];
    }
    sum += bias[n];
    sum *= scaling_factor;

    // Hardtanh
    sum = fmaxf(min_val, fminf(sum, max_val));

    // GELU approximation
    float gelu = sum * 0.5f * (1.0f + tanhf(0.7978845608f * (sum + 0.044715f * sum * sum * sum)));

    output[idx] = gelu;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor, float min_val, float max_val) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) == weight.size(0), "Input and weight dimensions mismatch");
    TORCH_CHECK(bias.size(0) == weight.size(1), "Bias and weight dimensions mismatch");

    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(1);

    auto output = torch::empty({M, N}, input.options());

    int total_elements = M * N;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        min_val,
        max_val,
        output.data_ptr<float>(),
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor, float min_val, float max_val);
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
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)
        self.gelu = nn.GELU()

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.scaling_factor,
            self.hardtanh.min_val,
            self.hardtanh.max_val
        )