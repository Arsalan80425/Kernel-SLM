import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LeakyReLU, sum, clamp, and GELU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_leaky_relu_sum_clamp_gelu_kernel(
    const float* input,
    const float* sum_tensor,
    float* output,
    int num_elements,
    float negative_slope,
    float min_val,
    float max_val
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = fmaxf(val * negative_slope, val);  // LeakyReLU
        val += sum_tensor[idx % sum_tensor_shape];  // Sum with sum_tensor
        val = fminf(fmaxf(val, min_val), max_val);  // Clamp
        float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        output[idx] = gelu;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor sum_tensor,
    float negative_slope,
    float min_val,
    float max_val
) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int sum_tensor_shape = sum_tensor.size(0);
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_leaky_relu_sum_clamp_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        sum_tensor.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        negative_slope,
        min_val,
        max_val
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor, float negative_slope, float min_val, float max_val);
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