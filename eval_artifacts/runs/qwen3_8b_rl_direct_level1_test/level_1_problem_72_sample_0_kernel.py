import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose3d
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
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;

    int c_in = c_out * in_channels / out_channels;
    int d_out = (b * stride_d + c_out * kernel_d - padding_d - output_padding_d) / stride_d;
    int h_out = (b * stride_h + c_out * kernel_h - padding_h - output_padding_h) / stride_h;
    int w_out = (b * stride_w + c_out * kernel_w - padding_w - output_padding_w) / stride_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_out * stride_d - kd + padding_d;
        if (d_in < 0 || d_in >= input.size(2)) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_out * stride_h - kh + padding_h;
            if (h_in < 0 || h_in >= input.size(3)) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_out * stride_w - kw + padding_w;
                if (w_in < 0 || w_in >= input.size(4)) continue;

                int input_idx = b * in_channels * input.size(2) * input.size(3) * input.size(4) +
                                c_in * input.size(2) * input.size(3) * input.size(4) +
                                d_in * input.size(3) * input.size(4) +
                                h_in * input.size(4) +
                                w_in;

                if (input_idx >= input.numel()) continue;

                int weight_idx = c_out * in_channels / groups * kernel_d * kernel_h * kernel_w +
                                 (c_in % groups) * kernel_d * kernel_h * kernel_w +
                                 kd * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;

                float val = input[input_idx] * weight[weight_idx];

                if (bias) {
                    val += bias[c_out];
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
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int d_out = (input.size(2) * stride_d - padding_d - output_padding_d) / stride_d;
    int h_out = (input.size(3) * stride_h - padding_h - output_padding_h) / stride_h;
    int w_out = (input.size(4) * stride_w - padding_w - output_padding_w) / stride_w;

    auto output = torch::empty({batch_size, out_channels, d_out, h_out, w_out}, input.options());

    int num_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv_transpose3d.kernel_size
        stride = self.conv_transpose3d.stride
        padding = self.conv_transpose3d.padding
        output_padding = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups
        bias = self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([], dtype=x.dtype, device=x.device)

        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2],
            groups
        )