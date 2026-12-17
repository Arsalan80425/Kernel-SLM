import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int output_batch,
    int output_channels,
    int output_depth,
    int output_height,
    int output_width,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_batch * output_channels * output_depth * output_height * output_width) {
        return;
    }

    // Calculate output indices
    int b = idx / (output_channels * output_depth * output_height * output_width);
    int rem = idx % (output_channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem = rem % (output_depth * output_height * output_width);
    int d = rem / (output_height * output_width);
    rem = rem % (output_height * output_width);
    int h = rem / output_width;
    int w = rem % output_width;

    // Calculate input indices
    int input_c = c * kernel_size * kernel_size * kernel_size;
    int input_d_start = d * stride - padding;
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_size; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d < 0 || input_d >= input_depth) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= input_height) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_idx = b * input_channels * input_depth * input_height * input_width +
                                (input_c / groups) * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;

                sum += input[input_idx];
            }
        }
    }

    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_batch = input_batch;
    int output_channels = input_channels / groups;
    int output_depth = input_depth + 2 * padding + output_padding;
    int output_height = input_height + 2 * padding + output_padding;
    int output_width = input_width + 2 * padding + output_padding;

    auto output = torch::empty({output_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_batch,
        output_channels,
        output_depth,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.groups
        )