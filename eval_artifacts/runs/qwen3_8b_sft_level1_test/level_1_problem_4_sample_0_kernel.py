import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for matrix-vector multiplication
source = """
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* output, int M, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = threadIdx.y; i < K; i += blockDim.y) {
        sum += A[row * K + i] * B[i];
    }

    __shared__ float shared_sum[256];
    const int lane = threadIdx.y;
    const int wid = threadIdx.x;

    shared_sum[lane] = sum;
    __syncthreads();

    if (lane == 0) {
        sum = (wid < blockDim.x) ? shared_sum[wid] : 0.0f;
        for (int s = blockDim.x/2; s > 0; s >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, s);
        }
        shared_sum[0] = sum;
    }
    __syncthreads();

    if (lane == 0 && wid == 0) {
        output[row] = shared_sum[0];
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    const int M = A.size(0);
    const int K = A.size(1);
    auto output = torch::empty({M, 1}, A.options());

    const int block_size = 256;
    const int grid_size = (M + block_size - 1) / block_size;
    const int threads_per_block = block_size;

    matmul_kernel<<<grid_size, threads_per_block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K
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