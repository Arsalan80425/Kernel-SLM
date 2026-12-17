import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, average pooling, sigmoid, and sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_pool_sigmoid_sum_kernel(
    const float* input,
    const float* conv_weight,
    const float* conv_bias,
    int input_channels,
    int output_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int pool_kernel_size,
    int stride,
    int padding,
    float* output,
    int output_height,
    int output_width,
    int total_elements
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= output_channels) return;

    int total_elements_per_batch = output_height * output_width;
    int idx = batch_idx * total_elements_per_batch;

    for (int i = idx; i < total_elements; i += blockDim.x) {
        float sum = 0.0f;
        int h = i / output_width;
        int w = i % output_width;

        for (int ph = 0; ph < pool_kernel_size; ++ph) {
            for (int pw = 0; pw < pool_kernel_size; ++pw) {
                int input_h = h * stride + ph;
                int input_w = w * stride + pw;

                if (input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                    int conv_idx = input_h * input_width + input_w;
                    sum += input[conv_idx];
                }
            }
        }

        sum /= (pool_kernel_size * pool_kernel_size);
        float sigmoid_val = 1.0f / (1.0f + expf(-sum));
        output[i] = sigmoid_val;
    }
}

torch::Tensor fused_conv_pool_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    int kernel_size,
    int pool_kernel_size,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_channels = conv_weight.size(0);
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, output_height, output_width}, input.options());

    int total_elements = batch_size * output_channels * output_height * output_width;

    fused_conv_pool_sigmoid_sum_kernel<<<batch_size, 256>>>(
        input.data_ptr<float>(),
        conv_weight.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        input_channels,
        output_channels,
        input_height,
        input_width,
        kernel_size,
        pool_kernel_size,
        stride,
        padding,
        output.data_ptr<float>(),
        output_height,
        output_width,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor conv_weight, torch::Tensor conv_bias, int kernel_size, int pool_kernel_size, int stride, int padding);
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
        return fused_ops.fused_conv_pool_sigmoid_sum_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.avg_pool.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )