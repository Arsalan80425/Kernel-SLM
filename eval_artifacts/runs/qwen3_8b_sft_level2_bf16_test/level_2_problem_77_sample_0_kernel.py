import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void scale_kernel(const float* input, float* output, float scale, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] * scale;
    }
}

__global__ void batch_norm_kernel(const float* input, float* output, const float* weight, const float* bias, float eps, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const float x = input[idx];
        const float inv_std = rsqrtf(x * x + eps);
        output[idx] = (x - 0.0f) * inv_std * weight[0] + bias[0];
    }
}

__global__ void global_avg_pool3d_kernel(const float* input, float* output, int batch_size, int channels, 
                                        int depth, int height, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = batch_size * channels;
    if (idx >= total_elements) return;

    const int b = idx / channels;
    const int c = idx % channels;

    float sum = 0.0f;
    for (int d = 0; d < depth; ++d) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                const int input_idx = b * channels * depth * height * width + 
                                     c * depth * height * width + 
                                     d * height * width + 
                                     h * width + w;
                sum += input[input_idx];
            }
        }
    }
    output[idx] = sum / (depth * height * width);
}

torch::Tensor scale_cuda(torch::Tensor input, float scale) {
    const int num_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    scale_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scale, num_elements);
    return output;
}

torch::Tensor batch_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps) {
    const int num_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    batch_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        eps,
        num_elements
    );
    return output;
}

torch::Tensor global_avg_pool3d_cuda(torch::Tensor input) {
    const int batch_size = input.size(0);
    const int channels = input.size(1);
    const int depth = input.size(2);
    const int height = input.size(3);
    const int width = input.size(4);
    torch::Tensor output = torch::empty({batch_size, channels}, input.options());
    
    const int block_size = 256;
    const int grid_size = (batch_size * channels + block_size - 1) / block_size;
    global_avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        depth,
        height,
        width
    );
    return output;
}
"""

cpp_src = """
torch::Tensor scale_cuda(torch::Tensor input, float scale);
torch::Tensor batch_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps);
torch::Tensor global_avg_pool3d_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scale_cuda', 'batch_norm_cuda', 'global_avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.Identity()  # Retained for state dict compatibility

    def forward(self, x):
        x = custom_ops.scale_cuda(x, self.scale_factor)
        x = custom_ops.batch_norm_cuda(x, self.batch_norm.weight, self.batch_norm.bias, self.batch_norm.eps)
        x = custom_ops.global_avg_pool3d_cuda(x)
        return x