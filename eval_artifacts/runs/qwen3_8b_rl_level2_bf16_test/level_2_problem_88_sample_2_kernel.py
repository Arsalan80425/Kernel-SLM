import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for optimized forward pass
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_swish_kernel(const float* A, const float* B, const float* bias, float* output, int M, int K, int N) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int col = threadIdx.x;
    if (row >= M || col >= N) return;

    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        int idx_A = row * K + k;
        int idx_B = k * N + col;
        val += A[idx_A] * B[idx_B];
    }
    val += bias[col];
    output[row * N + col] = val * __nv_fused_activation_op(val);
}

torch::Tensor gemm_swish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto output = torch::empty({M, N}, A.options());

    const float* A_ptr = A.data_ptr<float>();
    const float* B_ptr = B.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    int block_size = 256;
    dim3 grid(M);
    size_t shared_mem = block_size * sizeof(float);

    gemm_swish_kernel<<<grid, block_size, shared_mem>>>(
        A_ptr, B_ptr, bias_ptr, output_ptr, M, K, N
    );

    return output;
}

__global__ void groupnorm_mul_swish_kernel(const float* input, const float* weight, float* output, int N, int C, int H, int W, float eps) {
    int h = blockIdx.x;
    int w = blockIdx.y;
    int c = threadIdx.x;

    if (h >= H || w >= W || c >= C) return;

    float sum = 0.0f;
    for (int i = threadIdx.y; i < C; i += blockDim.y) {
        int idx = c * H * W + h * W + w;
        sum += input[idx + i * H * W] * input[idx + i * H * W];
    }

    float mean = sum / C;
    float var = 0.0f;
    for (int i = threadIdx.y; i < C; i += blockDim.y) {
        int idx = c * H * W + h * W + w;
        float val = input[idx + i * H * W] - mean;
        var += val * val;
    }
    var = var / C;

    float inv_std = rsqrtf(var + eps);
    for (int i = threadIdx.y; i < C; i += blockDim.y) {
        int idx = c * H * W + h * W + w;
        float val = (input[idx + i * H * W] - mean) * inv_std * weight[i] * __nv_fused_activation_op(val);
        output[idx + i * H * W] = val;
    }
}

torch::Tensor groupnorm_mul_swish_cuda(torch::Tensor input, torch::Tensor weight, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int block_size = 256;
    dim3 grid(H, W);

    groupnorm_mul_swish_kernel<<<grid, block_size, block_size * sizeof(float)>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(), N, C, H, W, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_swish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor groupnorm_mul_swish_cuda(torch::Tensor input, torch::Tensor weight, float eps);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_swish_cuda', 'groupnorm_mul_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        x = custom_ops.gemm_swish_cuda(self.gemm.weight, self.gemm.bias, x)
        x = custom_ops.groupnorm_mul_swish_cuda(x, self.multiply_weight, self.group_norm.eps)
        return x