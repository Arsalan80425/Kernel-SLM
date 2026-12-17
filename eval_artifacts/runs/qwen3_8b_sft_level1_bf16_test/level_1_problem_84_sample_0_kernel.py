import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused ConvTranspose2d and Tanh
source = """
#include <torch/extension.h>

__global__ void conv_transpose_tanh_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int input_channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    bool bias_enabled
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * output_channels * output_height * output_width) {
        return;
    }

    int b = index / (output_channels * output_height * output_width);
    int remaining = index % (output_channels * output_height * output_width);
    int oc = remaining / (output_height * output_width);
    remaining = remaining % (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    float sum = 0.0f;
    for (int i = 0; i < input_channels; ++i) {
        int input_h_start = h * stride - padding - output_padding;
        int input_w_start = w * stride - padding - output_padding;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= input_height) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_idx = b * input_channels * input_height * input_width +
                                i * input_height * input_width +
                                input_h * input_width +
                                input_w;
                float val = input[input_idx];
                sum += val * weight[i * kernel_size * kernel_size + kh * kernel_size + kw];
            }
        }
    }

    if (bias_enabled) {
        sum += bias[oc];
    }

    output[index] = tanhf(sum);
}

torch::Tensor conv_transpose_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int output_height = (input_height + 2 * padding - output_padding) / stride + 1;
    int output_width = (input_width + 2 * padding - output_padding) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, output_height, output_width}, input.options());

    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_channels,
        input_height,
        input_width,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        output_padding,
        bias.defined()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_tanh_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_transpose_tanh = load_inline(
    name='conv_transpose_tanh',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_tanh.conv_transpose_tanh_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.empty(0),
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )