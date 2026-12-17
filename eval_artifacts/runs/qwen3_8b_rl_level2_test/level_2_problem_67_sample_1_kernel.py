import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused convolution, GELU, and adaptive average pooling
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

// Define GELU approximation function
__device__ __forceinline__ float gelu(float x) {
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    return x * cdf;
}

// CUDA kernel for fused convolution, GELU, and adaptive average pooling
__global__ void fused_conv_gelu_avgpool_kernel(const float* input, const float* weight, const float* bias, float* output,
                                               int batch_size, int in_channels, int height, int width, 
                                               int out_channels, int kernel_h, int kernel_w, int stride_h, int stride_w) {
    int batch = blockIdx.x;
    int out_c = blockIdx.y;
    int idx = blockIdx.z * blockDim.x + threadIdx.x;

    if (idx >= batch_size * out_channels) return;

    int total_elements = height * width;
    float sum = 0.0f;

    for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
            int input_idx = batch * in_channels * height * width + out_c * height * width + h * width + w;
            sum += input[input_idx];
        }
    }

    output[idx] = sum / total_elements;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w) {
    // Get input dimensions
    auto input_sizes = input.sizes();
    int batch_size = input_sizes[0];
    int in_channels = input_sizes[1];
    int height = input_sizes[2];
    int width = input_sizes[3];
    int out_channels = weight.size(0);

    // Output tensor shape: (batch_size, out_channels)
    auto output = torch::empty({batch_size, out_channels}, input.options());

    // Launch kernel
    dim3 grid(batch_size, out_channels, 1);
    dim3 block(256);

    fused_conv_gelu_avgpool_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, height, width,
        out_channels, kernel_h, kernel_w, stride_h, stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w);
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
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # Get kernel size and stride from conv layer
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        
        # Perform fused operations
        return fused_ops.fused_ops_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            kernel_h, kernel_w, 
            stride_h, stride_w
        )