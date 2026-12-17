import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void matmul_kernel(const float *A, const float *B, float *C, int M, int K, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;

    float sum = 0.0f;
    for (int k = threadIdx.z; k < K; k += blockDim.z) {
        sum += A[i * K + k] * B[k * N + j];
    }
    sum = block_reduce_sum(sum);

    if (threadIdx.z == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        C[i * N + j] = sum;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const int block_size = 16;
    const int grid_size_x = (M + block_size - 1) / block_size;
    const int grid_size_y = (N + block_size - 1) / block_size;

    matmul_kernel<<<grid_size_x, grid_size_y, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

matmul_ext = load_inline(
    name='matmul_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_ext.matmul_cuda(A, B)