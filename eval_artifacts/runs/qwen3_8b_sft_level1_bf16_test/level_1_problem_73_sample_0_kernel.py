import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    int batch_size,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * output_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int n = index / (output_channels * output_depth * output_height * output_width);
    int rem = index % (output_channels * output_depth * output_height * output_width);
    int c_out = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    // Calculate input indices
    int c_in = c_out * input_channels / output_channels;
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;

    // Iterate over kernel window
    for (int kd = 0; kd < kernel_size; ++kd) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;

                if (d_in >= 0 && d_in < input_depth && h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                    int input_idx = n * input_channels * input_depth * input_height * input_width +
                                   c_in * input_depth * input_height * input_width +
                                   d_in * input_height * input_width +
                                   h_in * input_width +
                                   w_in;
                    sum += input[input_idx];
                }
            }
        }
    }

    int output_idx = n * output_channels * output_depth * output_height * output_width +
                    c_out * output_depth * output_height * output_width +
                    d_out * output_height * output_width +
                    h_out * output_width +
                    w_out;
    output[output_idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    TORCH_CHECK(input_channels % groups == 0, "Number of input channels must be divisible by groups");
    TORCH_CHECK(output_channels % groups == 0, "Number of output channels must be divisible by groups");

    int batch_size = input.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * output_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_size,
        stride,
        padding,
        groups,
        batch_size,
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
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int input_channels, int output_channels, int kernel_size, int stride, int padding, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_cuda.conv_transpose3d_cuda(
            x,
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.groups
        )