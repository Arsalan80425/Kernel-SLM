import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_conv_kernel(
    const float* input, float* output,
    int in_channels, int kernel_size, int stride, int padding,
    int batch_size, int input_height, int input_width,
    int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_height * output_width) return;

    int batch = idx / (output_height * output_width);
    int remaining = idx % (output_height * output_width);
    int out_h = remaining / output_width;
    int out_w = remaining % output_width;

    int start_h = out_h * stride - padding;
    int start_w = out_w * stride - padding;

    float sum = 0.0f;
    for (int c = 0; c < in_channels; ++c) {
        int in_h_start = start_h;
        int in_w_start = start_w;

        for (int kh = 0; kh < kernel_size; ++kh) {
            in_h_start += kh;
            if (in_h_start >= input_height) break;
            for (int kw = 0; kw < kernel_size; ++kw) {
                in_w_start += kw;
                if (in_w_start >= input_width) break;

                int input_idx = batch * in_channels * input_height * input_width +
                               c * input_height * input_width +
                               in_h_start * input_width +
                               in_w_start;
                sum += input[input_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_depthwise_conv_cuda(
    torch::Tensor input, int kernel_size, int stride, int padding
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    int batch = input.size(0);
    int channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch, channels, output_h, output_w}, input.options());

    int total_elements = batch * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        kernel_size,
        stride,
        padding,
        batch,
        input_h,
        input_w,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_conv_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_depthwise_conv_cuda(x, self.conv2d.kernel_size[0], self.conv2d.stride[0], self.conv2d.padding[0])