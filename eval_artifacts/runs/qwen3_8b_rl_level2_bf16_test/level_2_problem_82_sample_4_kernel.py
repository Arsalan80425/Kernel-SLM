import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused tanh, scaling, bias addition, and max pooling
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void tanh_scale_bias_kernel(const float* input, const float* bias, float scaling_factor,
                                      float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    // Calculate 4D indices
    int n = idx / (C * H * W);
    int rem = idx % (C * H * W);
    int c = rem / (H * W);
    rem %= H * W;
    int h = rem / W;
    int w = rem % W;

    // Compute tanh and scaling
    float val = tanhf(input[idx]) * scaling_factor;

    // Add bias (broadcasted)
    output[idx] = val + bias[c];
}

torch::Tensor tanh_scale_bias_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    auto output = torch::empty_like(input);
    int64_t numel = input.numel();
    const int block_size = 256;
    int grid_size = (numel + block_size - 1) / block_size;
    tanh_scale_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3)
    );
    return output;
}

torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size) {
    int H = input.size(2);
    int W = input.size(3);
    int output_H = (H - kernel_size) / 2 + 1;
    int output_W = (W - kernel_size) / 2 + 1;
    auto output = torch::empty({input.size(0), input.size(1), output_H, output_W}, input.options());

    int64_t numel = output.numel();
    const int block_size = 256;
    int grid_size = (numel + block_size - 1) / block_size;
    max_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        output_H,
        output_W,
        kernel_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor tanh_scale_bias_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size);
"""

# Compile and load CUDA extension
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
        x = self.conv(x)
        x = custom_ops.tanh_scale_bias_cuda(x, self.bias, self.scaling_factor)
        x = custom_ops.max_pool2d_cuda(x, self.max_pool.kernel_size)
        return x