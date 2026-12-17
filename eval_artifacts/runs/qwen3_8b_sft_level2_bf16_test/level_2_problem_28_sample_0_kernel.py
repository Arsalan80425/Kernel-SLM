import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused linear, instance norm, add, and multiply
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_instance_norm_add_mul_kernel(
    const float* input,
    const float* y,
    float* output,
    const float* weight,
    const float* bias,
    int num_elements,
    int batch_size,
    int out_features,
    float eps) {

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    const int feature_idx = idx % out_features;
    const int batch_idx = idx / out_features;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < batch_size; i += blockDim.x) {
        sum += input[idx + i * out_features];
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int i = threadIdx.x; i < blockDim.x; i += blockDim.x) {
        if (i < batch_size) {
            s_sum[i] += s_sum[i + blockDim.x];
        }
    }
    __syncthreads();

    float mean = s_sum[0] / batch_size;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < batch_size; i += blockDim.x) {
        sum_sq += (input[idx + i * out_features] - mean) * (input[idx + i * out_features] - mean);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < blockDim.x; i += blockDim.x) {
        if (i < batch_size) {
            sum_sq += (s_sum[i * blockDim.x + threadIdx.x] - mean) * (s_sum[i * blockDim.x + threadIdx.x] - mean);
        }
    }
    __syncthreads();

    float variance = sum_sq / batch_size;
    float inv_std = rsqrtf(variance + eps);

    for (int i = threadIdx.x; i < batch_size; i += blockDim.x) {
        float normalized = (input[idx + i * out_features] - mean) * inv_std;
        normalized = normalized * weight[feature_idx] + bias[feature_idx];
        output[idx + i * out_features] = (normalized + y[idx + i * out_features]) * y[idx + i * out_features];
    }
}

torch::Tensor fused_instance_norm_add_mul_cuda(
    torch::Tensor input,
    torch::Tensor y,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int batch_size = input.size(0);
    int out_features = input.size(1);

    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    fused_instance_norm_add_mul_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        y.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        num_elements,
        batch_size,
        out_features,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_instance_norm_add_mul_cuda(torch::Tensor input, torch::Tensor y, torch::Tensor weight, torch::Tensor bias, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_instance_norm_add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        return fused_ops.fused_instance_norm_add_mul_cuda(
            self.bmm(x),
            y,
            self.instance_norm.weight,
            self.instance_norm.bias,
            self.instance_norm.eps
        )