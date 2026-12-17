import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear + sum + max + mean + logsumexp operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_ops_kernel(const float* input, float* output, int out_features, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* row = input + batch_idx * out_features;
    float max_val = -INFINITY;
    float sum_val = 0.0f;

    // First pass: compute sum and find max
    for (int i = 0; i < out_features; ++i) {
        float val = row[i];
        sum_val += val;
        max_val = fmaxf(max_val, val);
    }

    // Second pass: compute mean
    float mean_val = sum_val / out_features;

    // Third and fourth passes: compute logsumexp twice
    float max1 = fmaxf(max_val, mean_val);
    float sum1 = 0.0f;
    for (int i = 0; i < out_features; ++i) {
        sum1 += expf(row[i] - max1);
    }
    float logsumexp1 = max1 + logf(sum1 / out_features);

    float max2 = fmaxf(max1, logsumexp1);
    float sum2 = 0.0f;
    for (int i = 0; i < out_features; ++i) {
        sum2 += expf(row[i] - max2);
    }
    float logsumexp2 = max2 + logf(sum2 / out_features);

    output[batch_idx] = logsumexp2;
}

torch::Tensor fused_ops_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int out_features = input.size(1);
    torch::Tensor output = torch::empty({batch_size, 1}, input.options());
    
    fused_ops_kernel<<<batch_size, 1>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        out_features,
        batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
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
        return fused_ops.fused_ops_cuda(x)