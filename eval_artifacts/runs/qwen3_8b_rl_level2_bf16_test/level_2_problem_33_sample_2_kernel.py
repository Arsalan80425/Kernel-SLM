import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for GEMM and scaling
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
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void gemm_scale_kernel(const float* A, const float* B, const float* scale, float* C, int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float val = 0.0f;
    for (int i = 0; i < K; ++i) {
        int A_idx = row * K + i;
        int B_idx = i * N + col;
        val += A[A_idx] * B[B_idx] * scale[col];
    }

    val = block_reduce_sum(val);
    C[row * N + col] = val;
}

torch::Tensor gemm_scale_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());
    int block_x = 32;
    int block_y = 32;
    dim3 grid((N + block_x - 1) / block_x, (M + block_y - 1) / block_y);
    size_t shared_mem = block_x * sizeof(float);
    gemm_scale_kernel<<<grid, dim3(block_x, block_y), shared_mem>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), scale.data_ptr<float>(), C.data_ptr<float>(), M, K, N
    );
    return C;
}

// Fused GEMM, scaling, and BN kernel
__global__ void fused_gemm_scale_bn_kernel(
    const float* A, const float* B, const float* scale, const float* gamma, const float* beta,
    const float* running_mean, const float* running_var, float* C, int M, int K, int N, float eps
) {
    extern __shared__ float sdata[];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float val = 0.0f;
    for (int i = 0; i < K; ++i) {
        int A_idx = row * K + i;
        int B_idx = i * N + col;
        val += A[A_idx] * B[B_idx] * scale[col];
    }

    float mean = running_mean[col];
    float var = running_var[col];
    val = (val - mean) / sqrtf(var + eps) * gamma[col] + beta[col];
    C[row * N + col] = val;
}

torch::Tensor fused_gemm_scale_bn_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor scale, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps
) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());
    int block_x = 32;
    int block_y = 32;
    dim3 grid((N + block_x - 1) / block_x, (M + block_y - 1) / block_y);
    size_t shared_mem = block_x * sizeof(float);
    fused_gemm_scale_bn_kernel<<<grid, dim3(block_x, block_y), shared_mem>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), scale.data_ptr<float>(), gamma.data_ptr<float>(),
        beta.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        C.data_ptr<float>(), M, K, N, eps
    );
    return C;
}
"""

cpp_src = """
torch::Tensor gemm_scale_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale);
torch::Tensor fused_gemm_scale_bn_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor scale, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_scale_cuda', 'fused_gemm_scale_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        # Fused GEMM, scaling, and BN
        return fused_ops.fused_gemm_scale_bn_cuda(
            self.gemm.weight, self.gemm.bias, self.scale, 
            self.bn.weight, self.bn.bias, 
            self.bn.running_mean, self.bn.running_var, 
            self.bn.eps
        )