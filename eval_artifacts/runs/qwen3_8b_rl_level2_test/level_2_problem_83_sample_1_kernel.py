import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_min_clamp_dropout_kernel(const float* input, float* output, float min_val, float max_val, float dropout_p, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        val = fminf(val, min_val);
        val = fmaxf(val, min_val);
        if (curand_uniform(&local_state) < dropout_p) {
            val = 0.0f;
        }
        output[idx] = val;
    }
}

torch::Tensor min_clamp_dropout_cuda(torch::Tensor input, float min_val, float max_val, float dropout_p) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetGeneratorSeed(gen, 12345);
    
    fused_min_clamp_dropout_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        min_val,
        max_val,
        dropout_p,
        size
    );
    
    curandDestroyGenerator(gen);
    return output;
}
"""

cpp_src = """
torch::Tensor min_clamp_dropout_cuda(torch::Tensor input, float min_val, float max_val, float dropout_p);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_clamp_dropout_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.min_value = min_value
        self.max_value = max_value
        self.dropout_p = dropout_p

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = fused_ops.min_clamp_dropout_cuda(x, self.min_value, self.max_value, self.dropout_p)
        return x