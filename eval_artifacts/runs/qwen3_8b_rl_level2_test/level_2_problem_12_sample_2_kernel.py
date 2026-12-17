import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, multiplication, and LeakyReLU
source = """
#include <torch/extension.h>

__global__ void gemm_leaky_relu_kernel(const float* A, const float* B, const float* bias, float* output, float multiplier, float negative_slope, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[k * N + n];
    }
    sum += bias[n];

    float val = sum * multiplier;
    output[idx] = val > 0.0f ? val : val * negative_slope;
}

torch::Tensor gemm_leaky_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());
    int total_elements = M * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    gemm_leaky_relu_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        multiplier,
        negative_slope,
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_leaky_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope);
"""

# Load the CUDA extension
gemm_leaky_relu = load_inline(
    name='gemm_leaky_relu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return gemm_leaky_relu.gemm_leaky_relu_cuda(
            self.gemm.weight, self.gemm.bias, x, self.multiplier, self.leaky_relu.negative_slope
        )