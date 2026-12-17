import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void tanh_scale_bias_kernel(
    const float* input,
    float scaling_factor,
    const float* bias,
    float* output,
    int num_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = tanhf(val);
        val *= scaling_factor;
        val += bias[idx % bias_dim];
        output[idx] = val;
    }
}

torch::Tensor tanh_scale_bias_cuda(
    torch::Tensor input,
    float scaling_factor,
    torch::Tensor bias
) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int bias_dim = bias.size(0);
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    tanh_scale_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        scaling_factor,
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}

torch::Tensor max_pool2d_cuda(
    torch::Tensor input,
    int kernel_size
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    int output_H = H / kernel_size;
    int output_W = W / kernel_size;
    
    auto output = torch::empty({N, C, output_H, output_W}, input.options());
    
    const int block_size = 256;
    int grid_size = N * C * output_H * output_W;
    
    max_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        N, C, H, W,
        output_H, output_W
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor tanh_scale_bias_cuda(torch::Tensor input, float scaling_factor, torch::Tensor bias);
torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['tanh_scale_bias_cuda', 'max_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        x = custom_ops.tanh_scale_bias_cuda(x, self.scaling_factor, self.bias)
        x = custom_ops.max_pool2d_cuda(x, self.max_pool.kernel_size[0])
        return x