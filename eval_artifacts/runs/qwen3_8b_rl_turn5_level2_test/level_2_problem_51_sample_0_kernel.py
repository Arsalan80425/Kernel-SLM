import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM + Add and GELU + Add operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

// Fused GEMM and Add (for linear layer with bias)
__global__ void gemm_add_kernel(const float* A, const float* B, float* C, const float* bias, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int row = idx / N;
    int col = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    sum += bias[col];

    C[idx] = sum;
}

torch::Tensor gemm_add_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 256;
    int num_elements = M * N;
    int grid_size = (num_elements + block_size - 1) / block_size;

    gemm_add_kernel<<<grid_size, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), output.data_ptr<float>(), bias.data_ptr<float>(), M, K, N);

    return output;
}

// Fused GELU and Add
__global__ void gelu_add_kernel(const float* x, const float* original_x, float* output, int B, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;

    int b = idx / C;
    int c = idx % C;

    float val = x[b * C + c];
    val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    output[b * C + c] = val + original_x[b * C + c];
}

torch::Tensor gelu_add_cuda(torch::Tensor x, torch::Tensor original_x) {
    int B = x.size(0);
    int C = x.size(1);
    auto output = torch::empty_like(x);

    int block_size = 256;
    int num_elements = B * C;
    int grid_size = (num_elements + block_size - 1) / block_size;

    gelu_add_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), original_x.data_ptr<float>(), output.data_ptr<float>(), B, C);

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_add_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor gelu_add_cuda(torch::Tensor x, torch::Tensor original_x);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_add_cuda', 'gelu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        # Fused GEMM and Add (linear layer + subtract)
        x = fused_ops.gemm_add_cuda(self.gemm.weight, self.gemm.bias, x)
        x = fused_ops.gelu_add_cuda(x, x)
        return x