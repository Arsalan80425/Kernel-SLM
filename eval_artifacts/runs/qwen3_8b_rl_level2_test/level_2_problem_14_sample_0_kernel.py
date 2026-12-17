import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GEMM, division, sum reduction, and scaling
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_gemm_sum_scale_kernel(const float* A, const float* B, float* C, int M, int K, float scaling_factor) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;

    for (int i = tid; i < K; i += blockDim.x) {
        sum += A[row * K + i] * B[i * M + tid];
    }

    sum = block_reduce_sum(sum);

    if (tid == 0) {
        C[row * M + tid] = sum * scaling_factor;
    }
}

torch::Tensor fused_gemm_sum_scale_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    const int block_size = 256;
    fused_gemm_sum_scale_kernel<<<M, block_size>>>(
        A.contiguous().data_ptr<float>(),
        B.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sum_scale_cuda(torch::Tensor A, torch::Tensor B, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sum_scale_cuda(x, self.weight, self.scaling_factor)