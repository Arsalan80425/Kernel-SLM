import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + BatchNorm + GELU + ReLU CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_bn_gelu_relu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float eps,
    float* output,
    int M,
    int K,
    int N
) {
    extern __shared__ float sdata[];
    int block_size = blockDim.x;
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Load weights into shared memory
    if (tid < K) {
        sdata[tid] = weight[tid * N + row];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < K; i += block_size) {
        sum += input[i * M] * sdata[i];
    }
    __syncthreads();

    __shared__ float ssum[256];
    ssum[tid] = sum;
    __syncthreads();

    if (tid == 0) {
        float block_sum = 0.0f;
        for (int i = 0; i < blockDim.x; i += blockDim.x/256) {
            block_sum += ssum[i];
        }
        sdata[0] = block_sum;
    }
    __syncthreads();

    float mean = sdata[0] / K;
    float var = 0.0f;
    for (int i = tid; i < K; i += block_size) {
        float diff = input[i * M] * sdata[i] - mean;
        var += diff * diff;
    }
    __syncthreads();

    __shared__ float svar[256];
    svar[tid] = var;
    __syncthreads();

    if (tid == 0) {
        float block_var = 0.0f;
        for (int i = 0; i < blockDim.x; i += blockDim.x/256) {
            block_var += svar[i];
        }
        sdata[0] = block_var / K;
    }
    __syncthreads();

    float inv_std = rsqrtf(sdata[0] + eps);
    float scaled = gamma[row] * inv_std;
    float shifted = beta[row] + running_mean[row] * scaled;
    float x = (input[tid * M] * sdata[tid] - running_mean[row]) * scaled + running_var[row] * scaled * gamma[row] + beta[row];

    // GELU and ReLU
    float gelu = x * 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[row * N + tid] = fmaxf(gelu, 0.0f);
}

torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps
) {
    auto output = torch::empty_like(weight);
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    int block_size = 256;
    int grid_size = N;
    size_t shared_mem_size = block_size * sizeof(float);

    fused_gemm_bn_gelu_relu_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps
);
"""

# Compile and load the CUDA extension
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
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.eps
        )