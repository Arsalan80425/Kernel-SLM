import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_bias_relu_kernel(const float* A, const float* B, const float* bias, float* output, int M, int K, int N) {
    extern __shared__ float shared_mem[];
    int row = blockIdx.x;
    int col = threadIdx.x;
    if (row >= M || col >= N) return;

    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        int A_idx = row * K + k;
        int B_idx = k * N + col;
        val += A[A_idx] * B[B_idx];
    }
    val += bias[col];
    output[row * N + col] = fmaxf(val, 0.0f);
}

torch::Tensor fused_gemm_bias_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto output = torch::empty({M, N}, A.options());

    dim3 grid(M);
    dim3 block(N);
    size_t shared_mem_size = K * sizeof(float);
    fused_gemm_bias_relu_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), M, K, N
    );
    return output;
}

__global__ void fused_group_norm_swish_kernel(const float* input, const float* gamma, const float* beta, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    int group_size = C / 32;
    int group_start = (n * C + c) / 32 * 32 * H * W;
    int group_offset = (n * C + c) % 32 * H * W;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = 0; i < 32 * H * W; ++i) {
        int offset = group_start + group_offset + i;
        if (offset >= N * C * H * W) break;
        float x = input[offset];
        sum += x;
        sum_sq += x * x;
    }

    float mean = sum / (32 * H * W);
    float var = sum_sq / (32 * H * W) - mean * mean;
    float inv_std = rsqrtf(var + 1e-5);

    float x = (input[idx] - mean) * inv_std * gamma[c] + beta[c];
    output[idx] = x * (1.0f / (1.0f + expf(-x)));
}

torch::Tensor fused_group_norm_swish_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);

    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    fused_group_norm_swish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), output.data_ptr<float>(),
        N, C, H, W
    );
    return output;
}

__global__ void fused_swish2_kernel(const float* input, const float* weight, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float x = input[idx];
    float swish = x * (1.0f / (1.0f + expf(-x)));
    output[idx] = swish * weight[idx] * (1.0f / (1.0f + expf(-swish * weight[idx])));
}

torch::Tensor fused_swish2_cuda(torch::Tensor input, torch::Tensor weight) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_swish2_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bias_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
torch::Tensor fused_group_norm_swish_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta);
torch::Tensor fused_swish2_cuda(torch::Tensor input, torch::Tensor weight);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bias_relu_cuda', 'fused_group_norm_swish_cuda', 'fused_swish2_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        x = fused_ops.fused_gemm_bias_relu_cuda(self.gemm.weight, self.gemm.bias, x)
        x = fused_ops.fused_group_norm_swish_cuda(x, self.group_norm.weight, self.group_norm.bias)
        x = fused_ops.fused_swish2_cuda(x, self.multiply_weight)
        return x