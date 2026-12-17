import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Add + HardSwish
source = """
#include <torch/extension.h>

__global__ void conv_transpose_add_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * D_out * H_out * W_out) return;

    int b = idx / (out_channels * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % out_channels;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices for each channel
    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int d_start = d_out * stride_d - padding_d;
        int h_start = h_out * stride_h - padding_h;
        int w_start = w_out * stride_w - padding_w;

        for (int kd = 0; kd < kernel_d; ++kd) {
            int d_in = d_start + kd;
            if (d_in < 0 || d_in >= D_in) continue;

            for (int kh = 0; kh < kernel_h; ++kh) {
                int h_in = h_start + kh;
                if (h_in < 0 || h_in >= H_in) continue;

                for (int kw = 0; kw < kernel_w; ++kw) {
                    int w_in = w_start + kw;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = b * in_channels * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    float val = input[input_idx] * weight[c_in * out_channels + c_out];

                    int output_idx = b * out_channels * D_out * H_out * W_out +
                                     c_out * D_out * H_out * W_out +
                                     d_out * H_out * W_out +
                                     h_out * W_out +
                                     w_in;
                    val += bias[c_out];
                    sum += val;
                }
            }
        }
    }

    // Apply HardSwish
    float x = sum / in_channels;
    float hardswish = x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
    output[idx] = hardswish;
}

torch::Tensor conv_transpose_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, weight.size(0), D_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        weight.size(0),
        D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        padding, padding, padding,
        output_padding, output_padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_add_hardswish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_add_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        return conv_ext.conv_transpose_add_hardswish_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )