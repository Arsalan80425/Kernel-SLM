import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU and ReLU
source = """
#include <torch/extension.h>

__global__ void gelu_relu_kernel(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        // Approximate GELU with tanh
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        float gelu = 0.5f * x * (1.0f + cdf);
        output[idx] = fmaxf(gelu, 0.0f);  // Apply ReLU
    }
}

torch::Tensor gelu_relu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    gelu_relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_relu_cuda(torch::Tensor input);
"""

# CUDA kernel for fused GEMM + BatchNorm + GELU + ReLU
source += """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <torch/extension.h>

#define WARP_SIZE 32

// Warp-level reduction for sum
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

// Block-level reduction for sum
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

// Fused GEMM + BatchNorm + GELU + ReLU kernel
__global__ void fused_gemm_batchnorm_gelu_relu_kernel(
    const float* A, const float* B, const float* gamma, const float* beta,
    float* C, float eps, int M, int K, int N) {

    extern __shared__ float sdata[];

    int block_rows = (M + blockDim.y - 1) / blockDim.y;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    // Load A^T (K x M)
    int a_tile_size = (K + 31) / 32 * 4;
    float* A_tile = sdata;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        A_tile[i * M + row] = A[row * K + i];
    }
    __syncthreads();

    // Compute C = A^T * B
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A_tile[k * M + row] * B[k * N + col];
    }

    // Apply BatchNorm and GELU-RELU
    int c = col;
    float inv_std = 1.0f / sqrtf(gamma[c] * gamma[c] + eps);
    float normalized = (sum - beta[c]) * inv_std;
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
    float gelu = 0.5f * normalized * (1.0f + cdf);
    C[row * N + col] = fmaxf(gelu, 0.0f);
}

torch::Tensor fused_gemm_batchnorm_gelu_relu_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor gamma, torch::Tensor beta,
    float eps) {

    int M = A.size(0), K = A.size(1), N = B.size(0);
    auto output = torch::empty({M, N}, A.options());

    int block_size = 256;
    int block_rows = (M + block_size - 1) / block_size;
    dim3 grid(M, N);

    size_t shared_mem = (K + 31) / 32 * 4 * sizeof(float);
    fused_gemm_batchnorm_gelu_relu_kernel<<<grid, block_size, shared_mem>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), gamma.data_ptr<float>(),
        beta.data_ptr<float>(), output.data_ptr<float>(), eps, M, K, N);

    return output;
}
"""

cpp_src += """
torch::Tensor fused_gemm_batchnorm_gelu_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Compile and load CUDA extensions
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'gelu_relu_cuda',
        'fused_gemm_batchnorm_gelu_relu_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)

    def forward(self, x):
        # Fused GEMM + BatchNorm + GELU + ReLU
        return fused_ops.fused_gemm_batchnorm_gelu_relu_cuda(
            self.gemm.weight, self.gemm.bias,
            self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.eps
        )