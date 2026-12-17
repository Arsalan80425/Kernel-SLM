import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear, subtract, multiply, and ReLU operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_linear_activation_kernel(const float *A, const float *B, float *C, float subtract_value, float multiply_value, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }

    float val = sum - subtract_value;
    val *= multiply_value;
    val = fmaxf(val, 0.0f);

    C[row * N + col] = val;
}

torch::Tensor fused_linear_activation_cuda(torch::Tensor A, torch::Tensor B, float subtract_value, float multiply_value, int M, int K, int N) {
    auto output = torch::empty({M, N}, A.options());
    int total_elements = M * N;
    const int block_size = 256;
    dim3 grid((total_elements + block_size - 1) / block_size);
    fused_linear_activation_kernel<<<grid, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        subtract_value,
        multiply_value,
        M,
        K,
        N
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_activation_cuda(torch::Tensor A, torch::Tensor B, float subtract_value, float multiply_value, int M, int K, int N);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        A = self.linear.weight
        B = self.linear.bias
        M = x.size(0)
        K = self.linear.in_features
        N = self.linear.out_features
        return fused_ops.fused_linear_activation_cuda(A, B, self.subtract_value, self.multiply_value, M, K, N)