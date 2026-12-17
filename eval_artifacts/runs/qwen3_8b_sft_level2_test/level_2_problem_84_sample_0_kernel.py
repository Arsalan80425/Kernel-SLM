import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM, BatchNorm, scaling, and Softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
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

__global__ void fused_gemm_bn_scale_softmax_kernel(const float *A, const float *B, const float *bias, const float *gamma, const float *beta, 
                                                  float *running_mean, float *running_var, float *inv_std, float *output, 
                                                  int M, int K, int N, float eps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    // GEMM: C[row][j] = sum_k (A[row][k] * B[k][j])
    float *C = output + row * N;
    for (int j = threadIdx.y; j < N; j += blockDim.y) {
        float val = 0.0f;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            val += A[row * K + k] * B[k * N + j];
        }
        val += bias[j];
        C[j * M + row] = val;
    }

    // Block reduction for sum and max
    float sum = block_reduce_sum(C[row * N]);

    // Compute softmax
    for (int j = threadIdx.y; j < N; j += blockDim.y) {
        float val = C[j * M + row];
        val -= sum;
        val = __expf(val);
        C[j * M + row] = val;
    }

    // Block reduction for max
    float max_val = block_reduce_sum(INF);
    max_val = (max_val == INF) ? sum : max_val;

    // Compute softmax
    for (int j = threadIdx.y; j < N; j += blockDim.y) {
        float val = C[j * M + row];
        val -= max_val;
        val = __expf(val);
        C[j * M + row] = val;
    }

    // Block reduction for sum
    float sum_exp = block_reduce_sum(INF);
    sum_exp = (sum_exp == INF) ? 0.0f : sum_exp;

    // Compute softmax
    for (int j = threadIdx.y; j < N; j += blockDim.y) {
        float val = C[j * M + row];
        val = (sum_exp > 0.0f) ? val / sum_exp : 0.0f;
        C[j * M + row] = val;
    }
}

torch::Tensor fused_gemm_bn_scale_softmax_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta, 
                                              torch::Tensor running_mean, torch::Tensor running_var, float eps, int M, int K, int N) {
    auto output = torch::empty({M, N}, A.options());
    const int block_size = 256;
    const int grid_size = (M + block_size - 1) / block_size;
    fused_gemm_bn_scale_softmax_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, eps
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_scale_softmax_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta, 
                                              torch::Tensor running_mean, torch::Tensor running_var, float eps, int M, int K, int N);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_scale_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_scale_softmax_cuda(
            self.gemm.weight, self.gemm.bias,
            self.bn.weight, self.bn.bias,
            self.bn.running_mean, self.bn.running_var,
            self.bn.eps,
            x.size(0), self.gemm.in_features, self.gemm.out_features
        )