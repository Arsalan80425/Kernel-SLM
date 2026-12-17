import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations: matmul + div + sum + scaling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_gemm_sum_kernel(const float* A, const float* B, float* C, float scaling_factor, int M, int K) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    float sum = 0.0f;

    for (int i = tid; i < K; i += stride) {
        sum += A[row * K + i] * B[i * K];
    }

    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        sdata[0] /= 2.0f;
        sdata[0] *= scaling_factor;
        C[row] = sdata[0];
    }
}

torch::Tensor fused_gemm_sum_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, 1}, A.options());
    const int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = block_size * sizeof(float);

    fused_gemm_sum_kernel<<<grid, block, shared_mem>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        scaling_factor,
        M,
        K
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sum_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sum_cuda(x, self.weight, self.scaling_factor)