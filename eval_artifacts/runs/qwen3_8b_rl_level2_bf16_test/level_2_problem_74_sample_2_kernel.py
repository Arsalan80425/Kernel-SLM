import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void leaky_relu_kernel(const float* input, float* output, float negative_slope, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        output[idx] = val > 0 ? val : val * negative_slope;
    }
}

__global__ void multiply_kernel(const float* input, const float* multiplier, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * multiplier[idx];
    }
}

torch::Tensor fused_leaky_relu_multiply_cuda(torch::Tensor input, torch::Tensor multiplier, float negative_slope) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    leaky_relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), negative_slope, size);
    multiply_kernel<<<num_blocks, block_size>>>(output.data_ptr<float>(), multiplier.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input) {
    auto sizes = input.sizes();
    int batch_size = sizes[0];
    int channels = sizes[1];
    int depth = sizes[2];
    int height = sizes[3];
    int width = sizes[4];
    int output_depth = (depth + 1) / 2;
    int output_height = (height + 1) / 2;
    int output_width = (width + 1) / 2;
    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, input.options());
    
    const int block_size = 256;
    int num_blocks = (output.numel() + block_size - 1) / block_size;
    
    dim3 grid(output.numel() / block_size + (output.numel() % block_size != 0));
    dim3 block(block_size);
    
    max_pool3d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        output_depth,
        output_height,
        output_width
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_leaky_relu_multiply_cuda(torch::Tensor input, torch::Tensor multiplier, float negative_slope);
torch::Tensor max_pool3d_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_leaky_relu_multiply_cuda', 'max_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = custom_ops.fused_leaky_relu_multiply_cuda(x, self.multiplier, self.leaky_relu.negative_slope)
        x = custom_ops.max_pool3d_cuda(x)
        return x