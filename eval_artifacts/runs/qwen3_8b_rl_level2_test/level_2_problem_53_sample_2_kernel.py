import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM + scaling + Hardtanh + GELU
source = """
#include <torch/extension.h>

__global__ void fused_gemm_act_kernel(const float* A, const float* B, float* C, float scaling, float min_val, float max_val, int M, int K, int N) {
    int row = blockIdx.x / blockDim.x;
    int col = blockIdx.x % blockDim.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    float sum = 0.0f;

    // Compute the sum for the row and column
    for (int k = tid; k < K; k += block_size) {
        sum += A[row * K + k] * B[k * N + col];
    }

    // Apply scaling and Hardtanh
    float scaled = sum * scaling;
    scaled = fmaxf(fminf(scaled, max_val), min_val);

    // Apply GELU
    float gelu = scaled * 0.5f * (1.0f + tanhf(0.7978845608f * (scaled + 0.044715f * scaled * scaled * scaled)));

    // Write to output
    C[row * N + col] = gelu;
}

torch::Tensor fused_gemm_act_cuda(torch::Tensor A, torch::Tensor B, float scaling, float min_val, float max_val) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());

    int threads_per_block = 256;
    int grid_size = (M * N + threads_per_block - 1) / threads_per_block;

    fused_gemm_act_kernel<<<grid_size, threads_per_block>>>(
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
torch::Tensor fused_gemm_act_cuda(torch::Tensor A, torch::Tensor B, float scaling, float min_val, float max_val);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_act_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        return fused_ops.fused_gemm_act_cuda(
            self.gemm.weight, 
            x, 
            self.scaling_factor, 
            self.hardtanh_min, 
            self.hardtanh_max
        )