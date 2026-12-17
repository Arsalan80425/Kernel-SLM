import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + GELU + AdaptiveAvgPool2d + Squeeze
source = """
#include <torch/extension.h>

__global__ void conv_gelu_avg_pool_squeeze_kernel(
    const float* input, const float* weight, const float* bias,
    float* output,
    int batch_size, int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_outputs = batch_size * out_channels;
    if (idx >= total_outputs) return;

    int b = idx / out_channels;
    int c = idx % out_channels;

    // Calculate output spatial dimensions
    int out_height = (input_height + 2*padding - kernel_size) / stride + 1;
    int out_width = (input_width + 2*padding - kernel_size) / stride + 1;

    // Apply convolution
    float sum = 0.0f;
    for (int h = 0; h < out_height; ++h) {
        for (int w = 0; w < out_width; ++w) {
            int input_h_start = h * stride - padding;
            int input_w_start = w * stride - padding;
            int input_h_end = input_h_start + kernel_size;
            int input_w_end = input_w_start + kernel_size;

            // Apply GELU during convolution
            for (int kh = 0; kh < kernel_size; ++kh) {
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int input_h = input_h_start + kh;
                    int input_w = input_w_start + kw;
                    if (input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                        int input_idx = b * in_channels * input_height * input_width +
                                      c * input_height * input_width +
                                      input_h * input_width +
                                      input_w;
                        float val = input[input_idx];
                        val = val * weight[c * in_channels + c] + bias[c];
                        val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
                        sum += val;
                    }
                }
            }
        }
    }

    // Apply adaptive average pooling
    sum /= (kernel_size * kernel_size);
    output[idx] = sum;
}

torch::Tensor conv_gelu_avg_pool_squeeze_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int input_height = input.size(2);
    int input_width = input.size(3);

    auto output = torch::empty({batch_size, out_channels}, input.options());

    int total_outputs = batch_size * out_channels;
    const int block_size = 256;
    int grid_size = (total_outputs + block_size - 1) / block_size;

    conv_gelu_avg_pool_squeeze_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_height, input_width,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_gelu_avg_pool_squeeze_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
);
"""

# Load the CUDA extension
conv_gelu_avg_pool = load_inline(
    name='conv_gelu_avg_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_gelu_avg_pool_squeeze_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return conv_gelu_avg_pool.conv_gelu_avg_pool_squeeze_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0]
        )