import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, BiasAdd, Hardtanh, Mish, and GroupNorm
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_bias_hardtanh_mish_kernel(const float* A, const float* B, const float* bias, float* C, int M, int K, int N, float eps) {
    extern __shared__ float sdata[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    // Load A and B
    float val = 0.0f;
    for (int i = threadIdx.y; i < K; i += blockDim.y) {
        val += A[row * K + i] * B[i * N + blockIdx.y];
    }

    // Apply bias and clamp
    val += bias[blockIdx.y];
    val = fmaxf(-1.0f, fminf(1.0f, val));

    // Apply Mish
    float x = val;
    float softplus = logf(1.0f + expf(x));
    val = x * tanhf(softplus);

    // Write to output
    C[row * N + blockIdx.y] = val;
}

torch::Tensor gemm_bias_hardtanh_mish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    dim3 grid(M, N);
    dim3 block(block_size, 16);
    size_t shared_mem = block_size * 16 * sizeof(float);

    gemm_bias_hardtanh_mish_kernel<<<grid, block, shared_mem>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(),
        C.data_ptr<float>(), M, K, N, 1e-5f
    );

    return C;
}

torch::Tensor group_norm_cuda(torch::Tensor x, int num_groups, torch::Tensor gamma, torch::Tensor beta) {
    int batch_size = x.size(0);
    int channels = x.size(1);
    int spatial_size = x.numel() / (batch_size * channels);

    auto C = torch::empty_like(x);
    auto sum_kernel = at::cuda::LinearAlgebra::sum_reduce;
    auto sum_sq_kernel = at::cuda::LinearAlgebra::sum_reduce;

    for (int g = blockIdx.x; g < num_groups; g += gridDim.x) {
        int start_ch = g * channels / num_groups;
        int end_ch = (g + 1) * channels / num_groups;

        for (int b = blockIdx.y; b < batch_size; b += gridDim.y) {
            float sum = 0.0f, sum_sq = 0.0f;

            for (int c = start_ch; c < end_ch; ++c) {
                for (int i = threadIdx.x; i < spatial_size; i += blockDim.x) {
                    int idx = b * channels * spatial_size + c * spatial_size + i;
                    sum += x[idx];
                    sum_sq += x[idx] * x[idx];
                }
            }

            sum = sum_kernel(sum, spatial_size);
            sum_sq = sum_sq_kernel(sum_sq, spatial_size);
            float mean = sum / spatial_size;
            float var = sum_sq / spatial_size - mean * mean;
            float inv_std = rsqrtf(var + eps);

            for (int c = start_ch; c < end_ch; ++c) {
                for (int i = threadIdx.x; i < spatial_size; i += blockDim.x) {
                    int idx = b * channels * spatial_size + c * spatial_size + i;
                    float val = (x[idx] - mean) * inv_std;
                    if (gamma.defined()) val *= gamma[c];
                    if (beta.defined()) val += beta[c];
                    C[idx] = val;
                }
            }
        }
    }

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_bias_hardtanh_mish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor group_norm_cuda(torch::Tensor x, int num_groups, torch::Tensor gamma, torch::Tensor beta);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_bias_hardtanh_mish_cuda', 'group_norm_cuda'],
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
        x = fused_ops.gemm_bias_hardtanh_mish_cuda(x, self.gemm.weight, self.bias)
        x = fused_ops.group_norm_cuda(x, self.groupnorm.num_groups, self.groupnorm.weight, self.groupnorm.bias)
        return x