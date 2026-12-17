import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, mask);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    return warp_reduce_sum(v);
}

__global__ void fused_ops_kernel(
    const float *A, int A_rows, int A_cols,
    const float *B, int B_rows, int B_cols,
    const float *bias, int bias_size,
    const float *x, int x_rows, int x_cols,
    float *output, int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    // GEMM
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmul(handle, ep, CUBLAS_OP_T, CUBLAS_OP_T,
        alpha, A, A_rows, A_cols, B, B_rows, B_cols,
        beta, bias, bias_size, bias, bias_size,
        output, output_cols, output, output_cols,
        ep, ep, nullptr, nullptr, 0, nullptr, 0, nullptr,
        &operation, &matmul_plan, stream);

    // Subtract
    for (int i = 0; i < x_cols; ++i) {
        output[idx * x_cols + i] -= bias[i];
    }

    // GlobalAvgPool
    float sum = 0.0f;
    for (int i = 0; i < x_cols; ++i) {
        sum += output[idx * x_cols + i];
    }
    float avg = sum / x_cols;

    // LogSumExp
    float max_val = -INFINITY;
    for (int i = 0; i < x_cols; ++i) {
        max_val = fmaxf(max_val, output[idx * x_cols + i]);
    }
    float sum_exp = 0.0f;
    for (int i = 0; i < x_cols; ++i) {
        sum_exp += expf(output[idx * x_cols + i] - max_val);
    }
    float lse = max_val + logf(sum_exp / x_cols);

    // GELU
    float gelu = 0.5f * lse * (1.0f + tanhf(0.7978845608f * (lse + 0.044715f * lse * lse * lse)));

    // ResidualAdd
    for (int i = 0; i < x_cols; ++i) {
        output[idx * x_cols + i] = gelu + x[idx * x_cols + i];
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor x) {
    int batch_size = x.size(0);
    int x_cols = x.size(1);
    torch::Tensor output = torch::empty_like(x);
    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(), A.size(0), A.size(1),
        B.data_ptr<float>(), B.size(0), B.size(1),
        bias.data_ptr<float>(), bias.size(0),
        x.data_ptr<float>(), x.size(0), x.size(1),
        output.data_ptr<float>(), batch_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor x);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.subtract = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            self.gemm.weight, self.gemm.bias, self.subtract, x
        )