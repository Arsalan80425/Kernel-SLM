import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix multiplication
source = """
#include <torch/extension.h>

__global__ void fused_matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.x;
    int col = blockIdx.y;
    int tid = threadIdx.x;

    float sum = 0.0f;
    int stride = blockDim.x;

    for (int i = tid; i < K; i += stride) {
        sum += A[row * K + i] * B[i * N + col];
    }

    __shared__ float shared_sum[256];
    int lane = tid % 32;
    int wid = tid / 32;

    shared_sum[lane] = sum;
    __syncthreads();

    if (wid == 0) {
        sum = (lane < 32) ? shared_sum[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, s);
        }
        if (lane == 0) {
            C[row * N + col] = sum;
        }
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    torch::Tensor C = torch::empty({M, N}, A.options());

    int block_size = 256;
    dim3 grid(M, N);
    dim3 block(block_size);

    fused_matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_matmul = load_inline(
    name='fused_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_matmul.matmul_cuda(A, B)