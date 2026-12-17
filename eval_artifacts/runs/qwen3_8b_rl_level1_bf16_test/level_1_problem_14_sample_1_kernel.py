import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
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
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__global__ void fused_triu_matmul_kernel(const float* A, const float* B, float* C, int N) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    const int stride = blockDim.x;

    float sum = 0.0f;
    float max_val = -INFINITY;

    for (int k = col; k < N; k += stride) {
        float a = (k < row) ? A[row * N + k] : 0.0f;
        float b = (k < col) ? B[k * N + col] : 0.0f;
        sum += a * b;
        max_val = fmaxf(max_val, fmaxf(a, b));
    }

    sum = block_reduce_sum(sum);
    max_val = block_reduce_max(max_val);

    if (col == 0) {
        C[row * N + col] = (sum != 0.0f) ? sum : max_val;
    }
}

torch::Tensor fused_triu_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto C = torch::empty_like(A);
    const int N = A.size(0);
    const int block_size = 256;
    const int grid_size = N;

    fused_triu_matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor fused_triu_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_triu_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_ops.fused_triu_matmul_cuda(A, B)