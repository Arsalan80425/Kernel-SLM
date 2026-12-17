import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matmul, scaling, and addition CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(int M, int K, int N, const float* A, const float* B, float* C, float scaling_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[k * N + j] * B[i * K + k];
    }

    float original_x = sum;
    C[idx] = original_x * scaling_factor + original_x;
}

torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor) {
    int M = B.size(0);
    int K = B.size(1);
    int N = A.size(1);

    auto output = torch::empty({M, N}, B.options());
    int total_elements = M * N;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_matmul_scale_add_kernel<<<grid_size, block_size>>>(
        M, K, N, A.data_ptr<float>(), B.data_ptr<float>(), output.data_ptr<float>(), scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_scale_add_cuda(
            self.matmul.weight, self.matmul.bias, self.scaling_factor
        )