import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM + BatchNorm + GELU + ReLU CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    val = (lane_id < num_warps) ? shm[lane_id] : 0.f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_gemm_bn_gelu_relu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, const float* gamma, const float* beta,
    const float* running_mean, const float* running_var,
    float eps, int M, int K, int N
) {
    extern __shared__ float smem[];
    float* s_input = smem;
    float* s_weight = smem + K * WARP_SIZE;
    float* s_bias = s_weight + K * N;
    float* s_gamma = s_bias + N;
    float* s_beta = s_gamma + N;
    float* s_running_mean = s_beta + N;
    float* s_running_var = s_running_mean + N;

    const int batch_idx = blockIdx.x;
    const int num_warps = blockDim.x / WARP_SIZE;

    // Load input and weight
    const float* input_tile = input + batch_idx * K;
    const float* weight_tile = weight + K * N;
    float val = 0.f;

    // Compute GEMM with warp-level reduction
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        val += input_tile[k] * weight_tile[k * N];
    }
    val = block_reduce_sum(val);
    val += bias[batch_idx];

    // Load normalization parameters
    const float* norm_params = s_running_mean + batch_idx * N;
    val = (val - norm_params[0]) / sqrtf(norm_params[1] + eps);

    // Apply GELU approximation and ReLU
    const float gelu_coeff = 0.044715f;
    const float gelu_val = 0.5f * val * (1.0f + tanhf(gelu_coeff * (val + 4.9f * val * val * val)));
    output[batch_idx * N + threadIdx.x] = fmaxf(gelu_val, 0.0f);

    // Store shared memory parameters
    s_input[threadIdx.x] = input_tile[threadIdx.x];
    s_weight[threadIdx.x] = weight_tile[threadIdx.x * N];
    s_bias[threadIdx.x] = bias[batch_idx];
    s_gamma[threadIdx.x] = gamma[batch_idx];
    s_beta[threadIdx.x] = beta[batch_idx];
    s_running_mean[threadIdx.x] = norm_params[0];
    s_running_var[threadIdx.x] = norm_params[1];
    __syncthreads();
}

torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean,
    torch::Tensor running_var, float eps
) {
    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);
    auto output = torch::empty({M, N}, input.options());

    const dim3 block(256);
    const dim3 grid(M);
    const size_t smem_size = (256 + N) * sizeof(float);

    fused_gemm_bn_gelu_relu_kernel<<<grid, block, smem_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(), eps,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean,
    torch::Tensor running_var, float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_gelu_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_gelu_relu_cuda(
            x, self.gemm.weight, self.gemm.bias,
            self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.batch_norm.eps
        )