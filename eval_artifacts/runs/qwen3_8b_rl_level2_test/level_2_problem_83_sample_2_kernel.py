import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused min-clamp and dropout operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_clamp_kernel(const float* input, float* output, float min_val, float max_val, int numel) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float val = input[idx];
        val = fminf(fmaxf(val, min_val), max_val);
        output[idx] = val;
    }
}

torch::Tensor fused_min_clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int numel = input.numel();
    const int block_size = 256;
    const int grid_size = (numel + block_size - 1) / block_size;
    fused_min_clamp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        min_val,
        max_val,
        numel
    );
    return output;
}

__global__ void fused_dropout_kernel(const float* input, float* output, float p, int numel) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        output[idx] = (rand() / (float)RAND_MAX) < p ? 0.0f : input[idx];
    }
}

torch::Tensor fused_dropout_cuda(torch::Tensor input, float p) {
    auto output = torch::empty_like(input);
    int numel = input.numel();
    const int block_size = 256;
    const int grid_size = (numel + block_size - 1) / block_size;
    fused_dropout_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        p,
        numel
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor fused_dropout_cuda(torch::Tensor input, float p);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_clamp_cuda', 'fused_dropout_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout_p = dropout_p

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = fused_ops.fused_min_clamp_cuda(x, self.min_value, self.max_value)
        x = fused_ops.fused_dropout_cuda(x, self.dropout_p)
        return x