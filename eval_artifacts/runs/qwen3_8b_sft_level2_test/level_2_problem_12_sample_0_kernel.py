import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, multiplication, and LeakyReLU
source = """
#include <torch/extension.h>

__global__ void fused_gemm_leakyrelu_kernel(const float *A, const float *B, const float *bias, float *output, 
                                           int M, int K, int N, float multiplier, float negative_slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[i * K + k] * B[k * N + j];
    }
    val += bias[j];
    val *= multiplier;
    val = (val > 0.0f) ? val : val * negative_slope;
    output[idx] = val;
}

torch::Tensor fused_gemm_leakyrelu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope) {
    auto output = torch::empty({A.size(0), B.size(1)}, A.options());
    int M = A.size(0), K = A.size(1), N = B.size(1);
    int total_elements = M * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_gemm_leakyrelu_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N,
        multiplier, negative_slope
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_leakyrelu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_leakyrelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return fused_ops.fused_gemm_leakyrelu_cuda(
            self.gemm.weight, 
            self.gemm.weight.t(),  # Transpose B for GEMM
            self.gemm.bias,
            self.multiplier,
            self.leaky_relu.negative_slope
        )