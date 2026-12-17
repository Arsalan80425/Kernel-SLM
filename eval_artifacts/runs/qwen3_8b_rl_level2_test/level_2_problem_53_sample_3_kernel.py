import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM + scaling + Hardtanh + GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_kernel(float *output, const float *input, const float *weight, const float *bias, int M, int K, int N, float scaling_factor, float min_val, float max_val) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[row * K + k] * weight[k * N + col];
    }
    sum += bias[col];
    sum *= scaling_factor;

    // Hardtanh
    sum = fmaxf(min_val, fminf(sum, max_val));

    // GELU approximation
    float gelu = sum * 0.5f * (1.0f + tanhf(0.7978845608f * (sum + 0.044715f * sum * sum * sum)));

    output[row * N + col] = gelu;
}

torch::Tensor fused_gemm_hardtanh_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor, float min_val, float max_val) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    torch::Tensor output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, K, N, scaling_factor, min_val, max_val
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_hardtanh_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor, float min_val, float max_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_hardtanh_gelu_cuda'],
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
        return fused_ops.fused_gemm_hardtanh_gelu_cuda(
            x, 
            self.gemm.weight, 
            self.gemm.bias, 
            self.scaling_factor, 
            self.hardtanh.min_val, 
            self.hardtanh.max_val
        )