import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for optimized operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void tanh_hardswish_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float tanh_x = tanhf(x);
        float hardswish = tanh_x * fminf(fmaxf(tanh_x + 3.0f, 0.0f), 6.0f) / 6.0f;
        output[idx] = hardswish;
    }
}

torch::Tensor tanh_hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    tanh_hardswish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor logsumexp_cuda(torch::Tensor x) {
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    auto output = torch::empty({N, 1, H, W}, x.options());

    int num_blocks = (N * H * W + 255) / 256;
    logsumexp_kernel<<<num_blocks, 256>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor tanh_hardswish_cuda(torch::Tensor input);
torch::Tensor logsumexp_cuda(torch::Tensor x);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['tanh_hardswish_cuda', 'logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
        self.tanh = nn.Tanh()
        self.hard_swish = nn.Hardswish()

    def forward(self, x):
        x = self.conv(x)
        x = self.group_norm(x)
        x = custom_ops.tanh_hardswish_cuda(x)
        x = x + x  # Residual addition (equivalent to x_hard_swish = x)
        x = custom_ops.logsumexp_cuda(x)
        return x