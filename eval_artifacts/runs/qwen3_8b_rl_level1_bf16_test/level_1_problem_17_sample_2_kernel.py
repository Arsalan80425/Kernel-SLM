import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    int tid = threadIdx.x * blockDim.y + threadIdx.y;
    int sdata_idx = tid * K + threadIdx.x;
    float* B_row = sdata + sdata_idx;

    float sum = 0.0f;

    for (int i = 0; i < K; i += blockDim.x * blockDim.y) {
        int b_row = i + threadIdx.x;
        int b_col = col;
        if (b_row < K) {
            float a_val = A[row * K + b_row];
            float b_val = B[b_col * K + b_row];
            sum += a_val * b_val;
        }
    }

    C[row * N + col] = sum;
}

torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());

    int block_x = 16;
    int block_y = 16;
    int block_size = block_x * block_y;

    int grid_x = (M + block_x - 1) / block_x;
    int grid_y = (N + block_y - 1) / block_y;

    size_t shared_mem_size = block_size * K * sizeof(float);

    fused_gemm_kernel<<<grid_x, block_y, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

fused_gemm = load_inline(
    name='fused_gemm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return fused_gemm.fused_gemm_cuda(A, B)