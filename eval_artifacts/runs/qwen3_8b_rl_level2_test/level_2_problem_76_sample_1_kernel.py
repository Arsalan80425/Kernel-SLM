import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + bias + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_gemm_add_relu_kernel(const float* A, const float* B, const float* bias, float* C, 
                                          int M, int K, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < K; i += stride) {
        sum += A[row * K + i] * B[i * N + tid];
    }

    float val = sum + bias[tid];
    C[row * N + tid] = val > 0.0f ? val : 0.0f;
}

torch::Tensor fused_gemm_add_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);

    fused_gemm_add_relu_kernel<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_add_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
"""

# Compile and load the CUDA extension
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
        return fused_ops.fused_gemm_add_relu_cuda(
            self.gemm.weight, x, self.bias
        )