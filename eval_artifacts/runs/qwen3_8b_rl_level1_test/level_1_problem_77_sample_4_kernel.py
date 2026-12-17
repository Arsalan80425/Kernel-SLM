import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_depth * output_height * output_width * out_channels) return;

    int n = idx / (output_depth * output_height * output_width);
    int remaining = idx % (output_depth * output_height * output_width);
    int d = remaining / (output_height * output_width);
    int remaining2 = remaining % (output_height * output_width);
    int h = remaining2 / output_width;
    int w = remaining2 % output_width;

    float sum = 0.0f;

    int k_start_d = d * stride - padding;
    int k_start_h = h * stride - padding;
    int k_start_w = w * stride - padding;

    for (int kd = 0; kd < kernel_size; ++kd) {
        int id = k_start_d + kd * dilation;
        if (id < 0 || id >= input_depth) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int ih = k_start_h + kh * dilation;
            if (ih < 0 || ih >= input_height) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int iw = k_start_w + kw * dilation;
                if (iw < 0 || iw >= input_width) continue;

                int input_idx = n * in_channels * input_depth * input_height * input_width +
                               id * in_channels * input_height * input_width +
                               ih * in_channels * input_width +
                               iw * in_channels;
                sum += input[input_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int in_channels, int out_channels, int kernel_size, int stride, int padding, int dilation) {
    int batch_size = input.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int in_channels, int out_channels, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose3d_cuda = load_inline(
    name='conv_transpose3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_cuda.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.in_channels,
            self.conv_transpose3d.out_channels,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.dilation
        )