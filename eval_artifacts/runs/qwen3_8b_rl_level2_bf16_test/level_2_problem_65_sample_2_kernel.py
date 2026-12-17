import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + AvgPool2d + Sigmoid + Sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_avg_pool_sigmoid_sum_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int H, int W,
    int kernel_size, int pool_kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    // Conv2d with stride 1 and padding
    float sum_val = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int h_start = i * stride - padding;
        for (int j = 0; j < kernel_size; ++j) {
            int w_start = j * stride - padding;
            if (h_start >= 0 && h_start < H && w_start >= 0 && w_start < W) {
                float val = input[n * C * H * W + c * H * W + h_start * W + w_start];
                sum_val += val;
            }
        }
    }

    // AvgPool2d with kernel_size and stride equal to kernel_size
    sum_val /= kernel_size * kernel_size;

    // Apply sigmoid
    sum_val = 1.0f / (1.0f + expf(-sum_val));

    // Write to output
    output[n * C + c] = sum_val;
}

torch::Tensor fused_conv_avg_pool_sigmoid_sum_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int pool_kernel_size, int stride, int padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({N, C}, input.options());

    int block_size = 256;
    int grid_size = (N * C + block_size - 1) / block_size;

    fused_conv_avg_pool_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_size, pool_kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_avg_pool_sigmoid_sum_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int pool_kernel_size, int stride, int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_avg_pool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_avg_pool_sigmoid_sum_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.avg_pool.kernel_size[0],
            self.conv.stride[0], self.conv.padding[0]
        )