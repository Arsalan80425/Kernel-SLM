import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, average pooling, and sigmoid
source = """
#include <torch/extension.h>

__global__ void fused_conv_avgpool_sigmoid_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int output_H, int output_W,
    int kernel_H, int kernel_W,
    int stride_pool, int padding_pool
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    int input_h_start = (n * H + padding) / stride;
    int input_w_start = (n * W + padding) / stride;

    float sum = 0.0f;
    for (int h = input_h_start; h < input_h_start + output_H; h += stride_pool) {
        for (int w = input_w_start; w < input_w_start + output_W; w += stride_pool) {
            int h_start = h * stride;
            int w_start = w * stride;
            float conv_val = 0.0f;

            for (int i = 0; i < kernel_H; ++i) {
                for (int j = 0; j < kernel_W; ++j) {
                    int h_in = h_start + i;
                    int w_in = w_start + j;
                    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                        conv_val += input[(n * C + c) * H * W + h_in * W + w_in];
                    }
                }
            }

            conv_val /= kernel_H * kernel_W;
            sum += 1.0f / (1.0f + expf(-conv_val));
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_conv_avgpool_sigmoid_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int pool_kernel_size,
    int pool_stride,
    int pool_padding
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int output_H = (H + 2 * padding - kernel_size) / stride + 1;
    int output_W = (W + 2 * padding - kernel_size) / stride + 1;
    output_H = (output_H + pool_padding - pool_kernel_size) / pool_stride + 1;
    output_W = (output_W + pool_padding - pool_kernel_size) / pool_stride + 1;

    auto output = torch::empty({N, C}, input.options());

    int total = N * C;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    fused_conv_avgpool_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        output_H, output_W,
        pool_kernel_size, pool_kernel_size,
        pool_stride, pool_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_avgpool_sigmoid_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int pool_kernel_size, int pool_stride, int pool_padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_avgpool_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_avgpool_sigmoid_cuda(
            x,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.avg_pool.kernel_size[0],
            self.avg_pool.stride[0],
            self.avg_pool.padding[0]
        )