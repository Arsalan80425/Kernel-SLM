import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, scaling, and addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(const float* mat, const float* x, float scaling, float* output, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += mat[row * K + k] * x[k];
    }

    float scaled_sum = sum * scaling;
    output[row] = scaled_sum + sum;
}

torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor mat, torch::Tensor x, float scaling) {
    TORCH_CHECK(mat.dim() == 2, "mat must be 2D");
    TORCH_CHECK(x.dim() == 2, "x must be 2D");
    TORCH_CHECK(mat.size(1) == x.size(1), "Incompatible dimensions");

    int M = mat.size(0);
    int K = mat.size(1);
    int N = x.size(1);

    auto output = torch::empty({M, N}, x.options());

    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_matmul_scale_add_kernel<<<grid_size, block_size>>>(
        mat.data_ptr<float>(),
        x.data_ptr<float>(),
        scaling,
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor mat, torch::Tensor x, float scaling);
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
            self.matmul.weight, x, self.scaling_factor
        )