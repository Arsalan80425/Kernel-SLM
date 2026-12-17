import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Scale + Global Average Pooling
source = """
#include <torch/extension.h>

__global__ void fused_kernel(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int H,
    int W,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    float multiplier
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * H * W;
    if (idx >= total_elements) return;

    int b = idx / (channels * H * W);
    int c = (idx / (H * W)) % channels;
    int h = (idx / W) % H;
    int w = idx % W;

    // Apply scaling
    float val = input[idx] * multiplier;

    // First global average pooling (reduce H and W)
    float sum_h = 0.0f;
    for (int i = 0; i < H; ++i) {
        sum_h += val;
    }
    float avg_h = sum_h / H;

    // Second global average pooling (reduce H and W again)
    float sum_final = 0.0f;
    for (int i = 0; i < H; ++i) {
        sum_final += avg_h;
    }
    float avg_final = sum_final / H;

    output[idx] = avg_final;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, float multiplier) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Calculate output dimensions after ConvTranspose
    int output_H = (H + 2 * padding - output_padding) / stride + 1;
    int output_W = (W + 2 * padding - output_padding) / stride + 1;

    // Apply kernel
    int num_blocks = (batch_size * channels * output_H * output_W + 255) / 256;
    fused_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        output_H,
        output_W,
        kernel_size,
        stride,
        padding,
        output_padding,
        multiplier
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, float multiplier);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0], self.conv_transpose.output_padding[0], self.multiplier)