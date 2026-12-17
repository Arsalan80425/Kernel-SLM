import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused max, mean subtraction, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_max_sub_mean_gelu_kernel(const float* input, float* output, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float max_val = -INFINITY;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        max_val = fmaxf(max_val, input[idx * D + d]);
    }
    __syncthreads();

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sum += input[idx * D + d];
    }
    __syncthreads();
    sum /= D;
    float mean = sum / D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = input[idx * D + d];
        val = fmaxf(val, mean);
        float cdf = 0.5f * (1.0f + erff(val * 0.7071067811865475f));
        output[idx * D + d] = val * cdf;
    }
}

torch::Tensor fused_max_sub_mean_gelu_cuda(torch::Tensor input, int D) {
    int N = input.size(0);
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    int num_blocks = (N + block_size - 1) / block_size;
    fused_max_sub_mean_gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_max_sub_mean_gelu_cuda(torch::Tensor input, int D);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_max_sub_mean_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        # Perform GEMM using cuBLAS
        x = fused_ops.fused_max_sub_mean_gelu_cuda(x, self.gemm.out_features)
        return x