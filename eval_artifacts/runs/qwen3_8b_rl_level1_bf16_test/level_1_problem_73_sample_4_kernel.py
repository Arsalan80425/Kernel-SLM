import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d with sum reduction
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_sum_kernel(
    const float* input,
    float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_batch, int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_batch * output_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int n = index / (output_channels * output_depth * output_height * output_width);
    int rem = index % (output_channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h = rem / output_width;
    int w = rem % output_width;

    // Calculate input indices
    int input_d_start = d * stride_d - padding_d;
    int input_h_start = h * stride_h - padding_h;
    int input_w_start = w * stride_w - padding_w;

    // Compute sum over input channels and kernel dimensions
    float sum = 0.0f;
    for (int input_c = c * groups; input_c < (c + 1) * groups; ++input_c) {
        for (int kd = 0; kd < kernel_d; ++kd) {
            int input_d = input_d_start + kd;
            if (input_d < 0 || input_d >= input_depth) continue;
            for (int kh = 0; kh < kernel_h; ++kh) {
                int input_h = input_h_start + kh;
                if (input_h < 0 || input_h >= input_height) continue;
                for (int kw = 0; kw < kernel_w; ++kw) {
                    int input_w = input_w_start + kw;
                    if (input_w < 0 || input_w >= input_width) continue;
                    int input_idx = input_n * input_channels * input_depth * input_height * input_width +
                                   input_c * input_depth * input_height * input_width +
                                   input_d * input_height * input_width +
                                   input_h * input_width +
                                   input_w;
                    sum += input[input_idx];
                }
            }
        }
    }

    // Write output
    int output_idx = n * output_channels * output_depth * output_height * output_width +
                     c * output_depth * output_height * output_width +
                     d * output_height * output_width +
                     h * output_width +
                     w;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_sum_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int groups
) {
    // Get input dimensions
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    // Calculate output dimensions
    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    // Create output tensor
    auto output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    // Launch kernel
    int num_blocks = output.numel() / 256 + (output.numel() % 256 != 0);
    conv_transpose3d_sum_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        output.size(0), output.size(1), output_depth, output_height, output_width,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_sum_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int groups);
"""

# Load the CUDA extension
conv_transpose3d_cuda = load_inline(
    name='conv_transpose3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_cuda.conv_transpose3d_sum_cuda(
            x,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.groups
        )