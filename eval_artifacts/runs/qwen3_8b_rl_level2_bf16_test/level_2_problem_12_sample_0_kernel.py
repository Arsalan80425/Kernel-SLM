import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM + bias + multiply + LeakyReLU
source = """
#include <torch/extension.h>

__global__ void fused_gemm_leaky_relu_kernel(
    const float* A, const float* B, const float* bias,
    float* C, float multiplier, float negative_slope,
    int M, int K, int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    // Load A row into shared memory
    __shared__ float shared_A[K];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        shared_A[i] = A[row * K + i];
    }
    __syncthreads();

    // Perform warp-level GEMM
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        sum += shared_A[i] * B[i * N];
    }

    // Load bias
    float bias_val = bias[row];

    // Compute final output
    float output = sum * multiplier + bias_val;
    output = (output > 0.0f) ? output : output * negative_slope;
    C[row * N] = output;
}

torch::Tensor fused_gemm_leaky_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    float multiplier, float negative_slope
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_leaky_relu_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        multiplier,
        negative_slope,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_leaky_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    float multiplier, float negative_slope
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return fused_ops.fused_gemm_leaky_relu_cuda(
            x, self.gemm.weight, self.gemm.bias,
            self.multiplier, self.leaky_relu.negative_slope
        )