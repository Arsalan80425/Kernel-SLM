import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + scaling + Hardtanh + GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_kernel(const float *A, const float *B, float *C, float scaling, float min_val, float max_val, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.y; i < K; i += blockDim.y) {
        sum += A[row * K + i] * B[i * N + threadIdx.x];
    }

    float val = sum * scaling;
    val = fmaxf(min_val, fminf(val, max_val));
    val = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    C[row * N + threadIdx.x] = val;
}

torch::Tensor gemm_hardtanh_gelu_cuda(torch::Tensor A, torch::Tensor B, float scaling, float min_val, float max_val) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());
    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size, 32);

    fused_kernel<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        scaling,
        min_val,
        max_val,
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_hardtanh_gelu_cuda(torch::Tensor A, torch::Tensor B, float scaling, float min_val, float max_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_hardtanh_gelu_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)
        self.gelu = nn.GELU()

    def forward(self, x):
        return fused_ops.gemm_hardtanh_gelu_cuda(
            self.gemm.weight, self.gemm.bias, x, self.scaling_factor, self.hardtanh.min_val, self.hardtanh.max_val
        )