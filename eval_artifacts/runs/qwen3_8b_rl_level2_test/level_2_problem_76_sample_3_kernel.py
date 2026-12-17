import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, bias add, and ReLU
source = """
#include <torch/extension.h>

__global__ void fused_gemm_add_relu_kernel(const float* A, const float* B, const float* bias, float* C, 
                                          int M, int K, int N, 
                                          int stride_A, int stride_B, int stride_bias, int stride_C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = M * N;
    if (idx >= total_elements) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int A_idx = i * stride_A + k * stride_A;
        int B_idx = k * stride_B + j * stride_B;
        sum += A[A_idx] * B[B_idx];
    }
    sum += bias[j];
    C[i * stride_C + j] = fmaxf(sum, 0.0f);
}

torch::Tensor fused_gemm_add_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int num_blocks = (M * N + block_size - 1) / block_size;

    fused_gemm_add_relu_kernel<<<num_blocks, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        bias.stride(0),
        C.stride(0), C.stride(1)
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_add_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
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
        self.bias = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        return fused_ops.fused_gemm_add_relu_cuda(
            self.gemm.weight, x, self.bias
        )