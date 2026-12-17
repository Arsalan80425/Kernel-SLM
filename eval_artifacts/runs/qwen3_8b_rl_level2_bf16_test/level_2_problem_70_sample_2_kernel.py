import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + sigmoid + scaling + add CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_gemm_sigmoid_scale_add_kernel(const float* A, const float* B, float* C, float scaling_factor, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[i * K + k] * B[k * N + j];
    }

    float sigmoid_val = 1.0f / (1.0f + expf(-sum));
    C[idx] = sigmoid_val * scaling_factor + sum;
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    int total_elements = M * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gemm_sigmoid_scale_add_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        scaling_factor,
        M,
        K,
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_scale_add_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sigmoid_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        A = self.gemm.weight
        B = self.gemm.bias
        return fused_ops.fused_gemm_sigmoid_scale_add_cuda(x, B, self.scaling_factor)