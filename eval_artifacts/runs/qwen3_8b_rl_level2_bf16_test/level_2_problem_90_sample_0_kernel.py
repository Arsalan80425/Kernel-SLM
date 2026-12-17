import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused LeakyReLU, add, clamp, and GELU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* input, const float* sum_tensor, float* output, int sum_tensor_size, int output_size, float negative_slope, float clamp_min, float clamp_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_size) return;

    // Compute sum_tensor index
    int sum_idx = idx % sum_tensor_size;
    float sum_val = sum_tensor[sum_idx];

    // LeakyReLU
    float leaky_relu = (input[idx] > 0.0f) ? input[idx] : input[idx] * negative_slope;

    // Add sum tensor
    float add_val = leaky_relu + sum_val;

    // Clamp
    float clamped = fmaxf(clamp_min, fminf(add_val, clamp_max));

    // GELU
    float gelu = clamped * 0.5f * (1.0f + tanhf(0.7978845608f * (clamped + 0.044715f * clamped * clamped * clamped)));

    output[idx] = gelu;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor, float negative_slope, float clamp_min, float clamp_max) {
    auto output = torch::empty_like(input);
    int64_t output_size = input.numel();
    int sum_tensor_size = sum_tensor.numel();

    const int block_size = 256;
    int num_blocks = (output_size + block_size - 1) / block_size;

    fused_ops_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        sum_tensor.data_ptr<float>(),
        output.data_ptr<float>(),
        sum_tensor_size,
        output_size,
        negative_slope,
        clamp_min,
        clamp_max
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor, float negative_slope, float clamp_min, float clamp_max);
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
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.sum_tensor,
            0.2,
            -1.0,
            1.0
        )