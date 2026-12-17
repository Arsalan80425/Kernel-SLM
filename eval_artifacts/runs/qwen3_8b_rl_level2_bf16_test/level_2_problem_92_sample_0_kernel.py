import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_hardswish_tanh_kernel(const float *input, float *output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float tanh_x = tanhf(x);
        float hardswish = tanh_x * fmaxf(fminf((x + 3.0f) / 6.0f, 1.0f), 0.0f);
        output[idx] = hardswish;
    }
}

torch::Tensor fused_hardswish_tanh_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_hardswish_tanh_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor logsumexp_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    auto output = torch::empty_like(input, torch::ScalarType::Float);
    int block_size = 256;
    int grid_size = input.numel() / N;
    logsumexp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, dim);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_hardswish_tanh_cuda(torch::Tensor input);
torch::Tensor logsumexp_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_hardswish_tanh_cuda', 'logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)

    def forward(self, x):
        x_conv = torch.nn.functional.conv2d(x, self.conv.weight, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
        x_norm = custom_ops.logsumexp_cuda(x_conv, 1)
        x_hard_swish = custom_ops.fused_hardswish_tanh_cuda(x_norm)
        x_res = x_conv + x_hard_swish
        x_logsumexp = custom_ops.logsumexp_cuda(x_res, 1)
        return x_logsumexp