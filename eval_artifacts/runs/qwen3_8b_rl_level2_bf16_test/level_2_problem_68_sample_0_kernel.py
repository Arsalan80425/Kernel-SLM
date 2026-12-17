import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + min + subtract operations
source = """
#include <torch/extension.h>

__global__ void fused_linear_min_subtract_kernel(
    const float* A, const float* B, const float* bias,
    const float* constant, float* output,
    int M, int K, int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    // Compute linear output: A[i][j] * B[j] + bias[i]
    float linear_output = A[i * K + j] * B[j] + bias[i];

    // Apply min and subtract
    float min_val = fminf(linear_output, *constant);
    output[idx] = min_val - *constant;
}

torch::Tensor fused_linear_min_subtract_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    torch::Tensor constant
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    int total_elements = M * N;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_linear_min_subtract_kernel<<<grid_size, block_size>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        constant.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_min_subtract_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias,
    torch::Tensor constant
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_min_subtract_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))

    def forward(self, x):
        return fused_ops.fused_linear_min_subtract_cuda(
            self.linear.weight, self.linear.bias, x, self.constant
        )