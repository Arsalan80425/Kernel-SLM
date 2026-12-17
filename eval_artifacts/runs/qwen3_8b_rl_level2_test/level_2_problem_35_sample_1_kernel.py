import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void hardswish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float shifted = fmaxf(0.0f, x + 3.0f) - 3.0f;
        output[idx] = x * fmaxf(0.0f, fminf(1.0f, shifted / 6.0f));
    }
}

torch::Tensor hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    hardswish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

__global__ void mish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float sp = log1pf(expf(x));
        output[idx] = tanhf(sp) * sp;
    }
}

torch::Tensor mish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    mish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

__global__ void fused_ops_kernel(const float* input, float* output, int size, float subtract_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx] - subtract_value;
        float shifted = fmaxf(0.0f, x + 3.0f) - 3.0f;
        x = x * fmaxf(0.0f, fminf(1.0f, shifted / 6.0f));
        float sp = log1pf(expf(x));
        output[idx] = tanhf(sp) * sp;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    fused_ops_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, subtract_value);
    return output;
}
"""

cpp_src = """
torch::Tensor hardswish_cuda(torch::Tensor input);
torch::Tensor mish_cuda(torch::Tensor input);
torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hardswish_cuda', 'mish_cuda', 'fused_ops_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_ops_cuda(x, self.subtract_value)
        x = self.pool(x)
        x = fused_ops.mish_cuda(x)
        return x