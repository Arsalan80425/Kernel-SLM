import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int in_channels,
    int out_channels,
    int depth_in,
    int height_in,
    int width_in,
    int depth_out,
    int height_out,
    int width_out,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * depth_out * height_out * width_out) {
        return;
    }

    int n = idx / (out_channels * depth_out * height_out * width_out);
    int c_out = (idx / (depth_out * height_out * width_out)) % out_channels;
    int d = (idx / (height_out * width_out)) % depth_out;
    int h = (idx / width_out) % height_out;
    int w = idx % width_out;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int input_d_start = d * stride - padding;
        int input_h_start = h * stride - padding;
        int input_w_start = w * stride - padding;

        for (int kd = 0; kd < kernel_size; ++kd) {
            int input_d = input_d_start + kd;
            if (input_d < 0 || input_d >= depth_in) continue;

            for (int kh = 0; kh < kernel_size; ++kh) {
                int input_h = input_h_start + kh;
                if (input_h < 0 || input_h >= height_in) continue;

                for (int kw = 0; kw < kernel_size; ++kw) {
                    int input_w = input_w_start + kw;
                    if (input_w < 0 || input_w >= width_in) continue;

                    int input_idx = n * in_channels * depth_in * height_in * width_in +
                                   c_in * depth_in * height_in * width_in +
                                   input_d * height_in * width_in +
                                   input_h * width_in +
                                   input_w;

                    int weight_idx = c_out * in_channels * kernel_size * kernel_size * kernel_size +
                                     c_in * kernel_size * kernel_size * kernel_size +
                                     kd * kernel_size * kernel_size +
                                     kh * kernel_size +
                                     kw;

                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int depth_in = input.size(2);
    int height_in = input.size(3);
    int width_in = input.size(4);
    int batch_size = input.size(0);

    int depth_out = (depth_in + 2 * padding - output_padding) / stride + output_padding;
    int height_out = (height_in + 2 * padding - output_padding) / stride + output_padding;
    int width_out = (width_in + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({batch_size, out_channels, depth_out, height_out, width_out}, input.options());

    int total_elements = batch_size * out_channels * depth_out * height_out * width_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        output_padding,
        in_channels,
        out_channels,
        depth_in,
        height_in,
        width_in,
        depth_out,
        height_out,
        width_out,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int output_padding);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0]
        )