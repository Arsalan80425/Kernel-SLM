import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + ReLU + division
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_div_kernel(
    const float *A, const float *B, const float *bias,
    float *C, float divisor,
    int M, int K, int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += A[row * K + k] * B[k * N + col];
    }
    val += bias[col];
    val = fmaxf(val, 0.0f) / divisor;
    C[row * N + col] = val;
}

torch::Tensor fused_linear_relu_div_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, float divisor
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_linear_relu_div_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        C.data_ptr<float>(), divisor,
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_linear_relu_div_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias, float divisor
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
            self.linear.weight, self.linear.bias,
            x, self.divisor
        )