import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int num_elements,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int b = idx / (output_channels * H_out * W_out);
    int remaining = idx % (output_channels * H_out * W_out);
    int oc = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int input_h = (h_out - 1) * stride - 2 * padding + kernel_size + output_padding;
    int input_w = (w_out - 1) * stride - 2 * padding + kernel_size + output_padding;

    float sum = 0.0f;

    for (int g = 0; g < groups; ++g) {
        int c_in = oc * groups + g;
        int c_out = oc;

        int input_c_start = c_in * input_channels / groups;
        int input_c_end = (c_in + 1) * input_channels / groups;

        for (int input_c = input_c_start; input_c < input_c_end; ++input_c) {
            int input_h_start = h_out * stride - padding;
            int input_w_start = w_out * stride - padding;

            for (int i = input_h_start; i <= input_h_start + kernel_size; ++i) {
                for (int j = input_w_start; j <= input_w_start + kernel_size; ++j) {
                    if (i >= 0 && i < input_h && j >= 0 && j < input_w) {
                        int input_idx = b * input_channels * input_h * input_w +
                                       input_c * input_h * input_w +
                                       i * input_w + j;
                        int weight_idx = c_in * output_channels * kernel_size * kernel_size +
                                        c_out * kernel_size * kernel_size +
                                        (i - input_h_start) * kernel_size + (j - input_w_start);
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
    }

    int output_idx = b * output_channels * H_out * W_out +
                    c_out * H_out * W_out +
                    h_out * W_out + w_out;
    if (bias) {
        output[output_idx] = sum + bias[oc];
    } else {
        output[output_idx] = sum;
    }
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding
) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int batch_size = input.size(0);

    int H_out = (input_h + 2 * padding - output_padding) / stride + 1;
    int W_out = (input_w + 2 * padding - output_padding) / stride + 1;
    int num_elements = batch_size * output_channels * H_out * W_out;

    auto output = torch::empty({batch_size, output_channels, H_out, W_out}, input.options());

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        input_channels / output_channels,
        num_elements,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0]
        )