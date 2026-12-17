import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused divide, max pool, and global average pooling
source = """
#include <torch/extension.h>

__global__ void fused_divide_max_pool_kernel(const float *input, float *output, int C, int D, int H, int W, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w) {
    int c = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    int h = blockIdx.z * blockDim.y + threadIdx.y;

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_divide_max_pool_cuda', 'fused_add_bias_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        x = self.conv(x)
        output_shape = x.size()
        output_size = output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] * output_shape[4]
        output = torch.empty(output_size, dtype=x.dtype, device=x.device)
        fused_divide_max_pool_cuda(
            x.data_ptr<float>(),
            output.data_ptr<float>(),
            self.conv.out_channels,
            x.size(2),
            x.size(3),
            x.size(4),
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.kernel_size[2],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.stride[2],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.padding[2],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.conv.dilation[2],
            output_shape[0],
            output_shape[1],
            output_shape[2],
            output_shape[3],
            output_shape[4],
            output.numel()
        )
        x = output.view(output_shape)
        x = x + self.bias
        x = fused_add_bias_sum_cuda(x, self.bias, x.size(0), x.size(1), x.size(2), x.size(3), x.size(4), self.sum_dim)
        return x