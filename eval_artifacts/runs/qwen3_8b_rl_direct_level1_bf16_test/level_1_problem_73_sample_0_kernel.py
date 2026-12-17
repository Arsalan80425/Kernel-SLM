import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose3d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int b = idx / (out_channels * output_depth * output_height * output_width);
    int remaining = idx % (out_channels * output_depth * output_height * output_width);
    int c = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    // Calculate input indices
    int input_d_start = d * stride - padding;
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    // Apply padding constraints
    input_d_start = max(input_d_start, 0);
    input_h_start = max(input_h_start, 0);
    input_w_start = max(input_w_start, 0);

    // Calculate output channel indices
    int c_out_start = c * kernel_size * kernel_size * kernel_size;
    int c_out_end = c_out_start + kernel_size * kernel_size * kernel_size;

    float sum = 0.0f;

    // Iterate over kernel window
    for (int kd = 0; kd < kernel_size; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d >= input_depth) break;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h >= input_height) break;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w >= input_width) break;

                // Calculate input channel index
                int input_c = (c_out_start + kd * kernel_size * kernel_size + kh * kernel_size + kw) / (kernel_size * kernel_size * kernel_size);
                int input_c_group = input_c / groups;

                // Apply weight and bias
                float val = input[input_c_group * in_channels * input_depth * input_height * input_width +
                                 input_c * input_depth * input_height * input_width +
                                 input_d * input_height * input_width +
                                 input_h * input_width +
                                 input_w] *
                            weight[input_c_group * groups * kernel_size * kernel_size * kernel_size +
                                   c * kernel_size * kernel_size * kernel_size +
                                   kd * kernel_size * kernel_size +
                                   kh * kernel_size +
                                   kw];

                if (bias) {
                    val += bias[c];
                }

                sum += val;
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);
    int groups = weight.size(1) / kernel_size * kernel_size;

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        groups,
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
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0]
        )