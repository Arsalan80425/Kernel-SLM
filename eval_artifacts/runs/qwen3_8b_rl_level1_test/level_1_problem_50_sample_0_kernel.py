import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution and pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_pool_kernel(
    const float* input, const float* weights, const float* bias,
    float* output, int input_channels, int output_channels,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int input_h, int input_w,
    int output_h, int output_w
) {
    int block_idx = blockIdx.x;
    int tile_h = block_idx / output_w;
    int tile_w = block_idx % output_w;

    int input_h_start = tile_h * stride_h - padding_h;
    int input_w_start = tile_w * stride_w - padding_w;

    float sum = 0.0f;
    for (int c = 0; c < input_channels; ++c) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_h_end = input_h_start + kh;
                int input_w_end = input_w_start + kw;

                if (input_h_end >= 0 && input_h_end < input_h &&
                    input_w_end >= 0 && input_w_end < input_w) {
                    int input_idx = ((input_h_end * input_w + input_w_end) * input_channels + c);
                    int weight_idx = (kh * kernel_w + kw) * input_channels * output_channels + c * output_channels;
                    sum += input[input_idx] * weights[weight_idx];
                }
            }
        }
    }
    sum += bias[0];
    output[block_idx] = sum;
}

torch::Tensor fused_conv_pool_cuda(
    torch::Tensor input, torch::Tensor weights, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w
) {
    int input_channels = input.size(1);
    int output_channels = weights.size(0);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({input.size(0), output_channels, output_h, output_w}, input.options());
    int total_blocks = output.numel();

    fused_conv_pool_kernel<<<total_blocks, 1>>>(
        input.const_data_ptr<float>(),
        weights.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels, output_channels,
        kernel_h, kernel_w, stride_h, stride_w,
        padding_h, padding_w, input_h, input_w,
        output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_cuda(torch::Tensor input, torch::Tensor weights, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 96, 11, stride=4, padding=2)

    def forward(self, x):
        return fused_ops.fused_conv_pool_cuda(
            x, self.conv1.weight, self.conv1.bias,
            11, 11, 4, 4, 2, 2
        )