import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d, AvgPool2d, Sigmoid, and Sum
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_pool_sigmoid_sum_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int kernel_size,
    int pool_kernel_size,
    int stride,
    int padding
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int input_stride = in_channels * in_height * in_width;
    int weight_stride = out_channels * in_channels * kernel_size * kernel_size;
    int bias_stride = out_channels;

    for (int channel = threadIdx.x; channel < out_channels; channel += blockDim.x) {
        float sum = 0.0f;

        int weight_idx = channel * weight_stride;
        float* weight_ptr = weight + weight_idx;
        float bias_val = bias[channel];

        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int input_start = batch_idx * input_stride;
                input_start += (channel - i) * in_height * in_width;
                input_start += (padding - j) * in_width;

                for (int h = 0; h < in_height; ++h) {
                    for (int w = 0; w < in_width; ++w) {
                        float val = input[input_start + h * in_width + w];
                        val = val * weight_ptr[i * kernel_size + j];
                        val += bias_val;
                        val = 1.0f / (1.0f + expf(-val));
                        sum += val;
                    }
                }
            }
        }

        output[batch_idx * out_channels + channel] = sum / (kernel_size * kernel_size);
    }
}

torch::Tensor fused_conv_pool_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int pool_kernel_size,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);
    int out_channels = weight.size(0);

    auto output = torch::empty({batch_size, out_channels}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    fused_conv_pool_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_height,
        in_width,
        out_channels,
        kernel_size,
        pool_kernel_size,
        stride,
        padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int pool_kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_pool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        pool_kernel_size = self.avg_pool.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        return fused_ops.fused_conv_pool_sigmoid_sum_cuda(
            x, self.conv.weight, self.conv.bias,
            kernel_size, pool_kernel_size, stride, padding
        )