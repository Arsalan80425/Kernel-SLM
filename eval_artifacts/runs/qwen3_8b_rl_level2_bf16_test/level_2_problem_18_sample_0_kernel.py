import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, sum, max, mean, and two logsumexp operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(const float* input, float* output, int batch_size, int out_features) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum_val = 0.0f;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        sum_val += input[batch_idx * out_features + i];
    }
    __syncthreads();

    float max_val = sum_val;
    float mean_val = sum_val / out_features;
    float logsumexp1 = logf(sumf(expf(sum_val)));

    // Second logsumexp is same as sum_val
    float logsumexp2 = logf(sumf(expf(sum_val)));

    output[batch_idx] = logsumexp2;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int out_features) {
    int batch_size = input.size(0);
    torch::Tensor output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    int grid_size = batch_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int out_features);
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
        return fused_ops.fused_ops_cuda(x, self.linear.out_features)