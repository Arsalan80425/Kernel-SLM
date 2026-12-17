import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matmul CUDA kernel
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x;
    if (row >= M) return;

    float sum = 0.0f;

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float a_val = A[row * K + i];
        float b_val = B[i * N];
        sum += a_val * b_val;
    }

    __shared__ float shared_sum[256];

    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        C[row * N] = shared_sum[0];
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());

    const int block_size = 256;
    const int grid_size = M;

    matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul_extension = load_inline(
    name='matmul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_extension.matmul_cuda(A, B)