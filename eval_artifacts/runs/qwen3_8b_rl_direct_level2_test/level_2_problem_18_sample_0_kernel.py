import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for the sequence of operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, int batch_size, int in_features, int out_features) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    // Linear layer: GEMM (C = A^T * B)
    float* C = output + batch_idx * out_features;
    for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
        float sum = 0.0f;
        for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
            sum += input[batch_idx * in_features + k] * weight[j * in_features + k];
        }
        C[j] = sum + bias[j];
    }

    // Sum reduction
    float sum = 0.0f;
    for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
        sum += C[j];
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        C[0] = s_sum[0];
    }

    // Max reduction
    float max_val = -INFINITY;
    for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
        max_val = fmaxf(max_val, C[j]);
    }
    __shared__ float s_max[256];
    s_max[threadIdx.x] = max_val;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        C[0] = s_max[0];
    }

    // Mean reduction
    float sum_mean = 0.0f;
    for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
        sum_mean += C[j];
    }
    __shared__ float s_sum_mean[256];
    s_sum_mean[threadIdx.x] = sum_mean;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum_mean[threadIdx.x] += s_sum_mean[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        C[0] = s_sum_mean[0] / out_features;
    }

    // LogSumExp
    float max_val_lse = -INFINITY;
    for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
        max_val_lse = fmaxf(max_val_lse, C[j]);
    }
    __shared__ float s_max_lse[256];
    s_max_lse[threadIdx.x] = max_val_lse;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_max_lse[threadIdx.x] = fmaxf(s_max_lse[threadIdx.x], s_max_lse[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        C[0] = s_max_lse[0];
    }

    float sum_lse = 0.0f;
    for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
        sum_lse += expf(C[j] - s_max_lse[0]);
    }
    __shared__ float s_sum_lse[256];
    s_sum_lse[threadIdx.x] = sum_lse;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum_lse[threadIdx.x] += s_sum_lse[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        C[0] = s_max_lse[0] + logf(s_sum_lse[0] / out_features);
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, 1}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.linear.weight, self.linear.bias)