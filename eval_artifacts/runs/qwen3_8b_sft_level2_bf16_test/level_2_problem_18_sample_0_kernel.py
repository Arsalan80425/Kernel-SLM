import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for linear + sum + max + mean + logsumexp
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(const float* input, float* output, int num_features, float* weight, float* bias, int batch_size) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Load weight and bias
    float w = weight[tid];
    float b = bias[tid];

    // Compute linear output
    float val = input[batch_idx * num_features + tid] * w + b;

    // Sum reduction
    float sum_val = val;
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        sum_val += __shfl_down_sync(0xffffffff, sum_val, s);
    }

    // Max reduction
    float max_val = sum_val;
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, s));
    }

    // Mean reduction
    float mean_val = max_val;
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        mean_val += __shfl_down_sync(0xffffffff, mean_val, s);
    }
    mean_val /= blockDim.x;

    // First logsumexp
    float lse1 = logf(mean_val);
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        lse1 = logf(expf(lse1) + expf(__shfl_down_sync(0xffffffff, lse1, s)));
    }

    // Second logsumexp
    float lse2 = logf(lse1);
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        lse2 = logf(expf(lse2) + expf(__shfl_down_sync(0xffffffff, lse2, s)));
    }

    // Write output
    if (tid == 0) output[batch_idx] = lse2;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int batch_size = input.size(0);
    int num_features = input.size(1);
    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    fused_ops_kernel<<<batch_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        num_features,
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        batch_size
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