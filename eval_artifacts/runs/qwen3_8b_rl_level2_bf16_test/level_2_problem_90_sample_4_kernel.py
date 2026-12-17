import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused operations CUDA kernel
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* input, const float* sum_tensor, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        // LeakyReLU
        x = (x > 0) ? x : 0.2f * x;
        // Add sum_tensor
        x += sum_tensor[0];
        // Clamp
        x = fminf(fmaxf(x, -1.0f), 1.0f);
        // GELU (tanh approximation)
        const float sqrt2pi = 0.7978845608f;
        const float x_cubed = x * x * x;
        x = 0.5f * x * (1.0f + tanhf(sqrt2pi * (x + 0.044715f * x_cubed)));
        output[idx] = x;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), sum_tensor.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor);
"""

# Load CUDA extension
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
        x = self.conv(x)
        return fused_ops.fused_ops_cuda(x, self.sum_tensor)