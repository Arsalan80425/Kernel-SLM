import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <torch/extension.h>

#define WARP_SIZE 32

// Fused GEMM + Bias + Hardtanh + Mish kernel
__global__ void fused_gemm_bias_hardtanh_mish_kernel(
    const float* A, const float* B, const float* bias,
    float* output, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + threadIdx.y];
    }

    // Add bias and apply Hardtanh
    float val = sum + bias[threadIdx.y];
    val = fmaxf(-1.0f, fminf(val, 1.0f));

    // Compute Mish activation
    float softplus = logf(1.0f + expf(val));
    val = val * tanhf(softplus);

    output[row * N + threadIdx.y] = val;
}

// Optimized GEMM using cuBLASLt
torch::Tensor fused_gemm_bias_hardtanh_mish_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 32;
    dim3 grid((M + block_size - 1) / block_size);
    dim3 block(block_size, N);

    fused_gemm_bias_hardtanh_mish_kernel<<<grid, block>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N
    );

    return output;
}

// GroupNorm kernel with reduction
__global__ void groupnorm_kernel(
    const float* input, float* output, 
    const float* gamma, const float* beta,
    int N, int C, int H, int W, int G, float eps) {
    
    int g = blockIdx.x;
    int n = blockIdx.y;
    int c_start = blockIdx.z * G;
    int c_end = min(c_start + G, C);

    for (int c = c_start; c < c_end; ++c) {
        int group_size = H * W;
        float sum = 0.0f, sum_sq = 0.0f;

        // Warp-level reduction for sum and sum_sq
        __shared__ float s_sum[32], s_sum_sq[32];
        for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
            int idx = n * C * H * W + c * H * W + i;
            float val = input[idx];
            sum += val;
            sum_sq += val * val;
        }

        // Warp reduction
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
            sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
        }

        if (threadIdx.x == 0) {
            s_sum[0] = sum;
            s_sum_sq[0] = sum_sq;
            __syncthreads();
        }

        // Compute mean and variance
        float mean = s_sum[0] / group_size;
        float variance = (s_sum_sq[0] / group_size) - (mean * mean);

        // Normalize and apply affine
        for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
            int idx = n * C * H * W + c * H * W + i;
            float val = input[idx] - mean;
            val /= sqrtf(variance + eps);
            val = val * gamma[c] + beta[c];
            output[idx] = val;
        }
    }
}

// GroupNorm wrapper
torch::Tensor groupnorm_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = num_groups;

    auto output = torch::empty_like(input);

    dim3 grid(N, C / G, G);
    dim3 block(32);

    groupnorm_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(), output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(), beta.const_data_ptr<float>(),
        N, C, H, W, G, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bias_hardtanh_mish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bias_hardtanh_mish_cuda', 'groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.hardtanh = nn.Hardtanh()
        self.mish = nn.Mish()
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)

    def forward(self, x):
        x = fused_ops.fused_gemm_bias_hardtanh_mish_cuda(self.gemm.weight, self.gemm.bias, self.bias)
        x = fused_ops.groupnorm_cuda(x, self.groupnorm.weight, self.groupnorm.bias, self.groupnorm.num_groups, self.groupnorm.eps)
        return x