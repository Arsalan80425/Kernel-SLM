import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, int num_features, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* batch_ptr = input + batch_idx * num_features;
    float* output_ptr = output + batch_idx;

    float sum_val = 0.0f;
    for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
        sum_val += batch_ptr[i];
    }
    __syncthreads();

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
        max_val = fmaxf(max_val, batch_ptr[i]);
    }
    __syncthreads();

    float mean_val = sum_val / num_features;

    float logsumexp1 = -INFINITY;
    for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
        float val = batch_ptr[i];
        logsumexp1 = fmaxf(logsumexp1, val);
    }
    __syncthreads();

    float logsumexp2 = -INFINITY;
    for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
        float val = batch_ptr[i];
        logsumexp2 = fmaxf(logsumexp2, val);
    }
    __syncthreads();

    *output_ptr = logsumexp2;
}

torch::Tensor fused_ops_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int num_features = input.size(1);
    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    int grid_size = batch_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        num_features,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input);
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
        x = self.linear(x)
        return fused_ops.fused_ops_cuda(x)