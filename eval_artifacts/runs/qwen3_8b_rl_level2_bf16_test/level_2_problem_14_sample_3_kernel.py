import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, division, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_gemm_div_sum_scale_kernel(const float* A, const float* B, float* C, int M, int K, int N, float scale) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float val = A[row * K + i] * B[i * N];
        val /= 2.0f;
        sum += val;
    }

    // Block reduction for sum
    __shared__ float shared[256];
    shared[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        C[row] = shared[0] * scale;
    }
}

torch::Tensor fused_gemm_div_sum_scale_cuda(torch::Tensor A, torch::Tensor B, float scale) {
    auto C = torch::empty({A.size(0), 1}, A.options());
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_div_sum_scale_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N, scale
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_div_sum_scale_cuda(torch::Tensor A, torch::Tensor B, float scale);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_div_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_div_sum_scale_cuda(x, self.weight, self.scaling_factor)