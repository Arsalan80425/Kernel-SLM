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
    int d_out = (b * in_channels * kernel_d + c_in * kernel_d + padding_d) / stride_d;
    int h_out = (b * in_channels * kernel_h + c_in * kernel_h + padding_h) / stride_h;
    int w_out = (b * in_channels * kernel_w + c_in * kernel_w + padding_w) / stride_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_out * stride_d - kd - padding_d;
        if (d_in < 0 || d_in >= in_channels) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_out * stride_h - kh - padding_h;
            if (h_in < 0 || h_in >= in_channels) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_out * stride_w - kw - padding_w;
                if (w_in < 0 || w_in >= in_channels) continue;

                int input_idx = b * in_channels * kernel_d * kernel_h * kernel_w +
                                c_in * kernel_d * kernel_h * kernel_w +
                                kd * kernel_h * kernel_w +
                                kh * kernel_w +
                                kw;

                sum += input[input_idx] * weight[c_out * in_channels * kernel_d * kernel_h * kernel_w +
                                                c_in * kernel_d * kernel_h * kernel_w +
                                                kd * kernel_h * kernel_w +
                                                kh * kernel_w +
                                                kw];
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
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
    int kernel_size = kernel_d * kernel_h * kernel_w;
    int stride_size = stride_d * stride_h * stride_w;
    int padding_size = padding_d * padding_h * padding_w;
    int output_padding_size = output_padding_d * output_padding_h * output_padding_w;

    auto output = torch::empty({batch_size, out_channels, kernel_d, kernel_h, kernel_w}, input.options());

    int total_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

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
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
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
        kernel_d, kernel_h, kernel_w = self.conv_transpose3d.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose3d.stride
        padding_d, padding_h, padding_w = self.conv_transpose3d.padding
        output_padding_d, output_padding_h, output_padding_w = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups

        weight = self.conv_transpose3d.weight
        bias = self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([], device=x.device, dtype=x.dtype)

        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            weight,
            bias,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            output_padding_d, output_padding_h, output_padding_w,
            groups
        )