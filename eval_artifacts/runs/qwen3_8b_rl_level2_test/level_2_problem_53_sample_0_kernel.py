import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + scaling + Hardtanh + GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_hardtanh_gelu_kernel(
    const float* A,
    const float* B,
    float* C,
    float scaling_factor,
    float min_val,
    float max_val,
    int M,
    int K,
    int N
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load B matrix rows into shared memory
    int tile_offset = threadIdx.x * K;
    float val = 0.0f;
    for (int i = tile_offset; i < K; i += blockDim.x) {
        val += B[i * N + threadIdx.y];
    }
    sdata[threadIdx.x * K + threadIdx.y] = val;
    __syncthreads();

    // Compute partial sums for row
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        val += sdata[i * K + threadIdx.y];
    }
    sdata[threadIdx.x * K + threadIdx.y] = val;
    __syncthreads();

    // Apply scaling and Hardtanh
    val *= scaling_factor;
    val = fmaxf(fminf(val, max_val), min_val);

    // Compute GELU
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    val = val * cdf;

    // Write final result
    C[row * N + threadIdx.y] = val;
}

torch::Tensor fused_gemm_hardtanh_gelu_cuda(
    torch::Tensor A,
    torch::Tensor B,
    float scaling_factor,
    float min_val,
    float max_val
) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Matrices must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch");

    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    int block_size = 256;
    int threads = block_size;
    int blocks = (M + block_size - 1) / block_size;

    fused_gemm_hardtanh_gelu_kernel<<<blocks, threads, K * N * sizeof(float)>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        scaling_factor,
        min_val,
        max_val,
        M,
        K,
        N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_hardtanh_gelu_cuda(
    torch::Tensor A,
    torch::Tensor B,
    float scaling_factor,
    float min_val,
    float max_val
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_hardtanh_gelu_cuda'],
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
        return fused_ops.fused_gemm_hardtanh_gelu_cuda(
            self.gemm.weight,
            self.gemm.bias,
            self.scaling_factor,
            self.hardtanh.min_val,
            self.hardtanh.max_val
        )