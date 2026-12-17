import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ConvTranspose3d + Add + HardSwish CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_add_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = out_channels * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    int c_out = idx / (D_out * H_out * W_out);
    int remainder = idx % (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input spatial positions
    int d_in_start = d_out * stride_d - padding_d - output_padding_d;
    int h_in_start = h_out * stride_h - padding_h - output_padding_h;
    int w_in_start = w_out * stride_w - padding_w - output_padding_w;

    // Compute sum over input channels and kernel
    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int kd = 0; kd < kernel_size_d; ++kd) {
            for (int kh = 0; kh < kernel_size_h; ++kh) {
                for (int kw = 0; kw < kernel_size_w; ++kw) {
                    int d_in = d_in_start + kd;
                    int h_in = h_in_start + kh;
                    int w_in = w_out_start + kw;
                    if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        int input_idx = c_in * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                        int weight_idx = c_in * kernel_size_d * kernel_size_h * kernel_size_w + kd * kernel_size_h * kernel_size_w + kh * kernel_size_w + kw;
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
    }

    // Apply bias and activation
    float val = sum + bias[c_out];
    float hardswish = val * __fdividef(__fadd_rn(val + 3.0f, -6.0f) * 0.5f + 1.5f);
    output[idx] = hardswish;
}

torch::Tensor fused_conv_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int N = input.size(0);
    int in_channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int out_channels = weight.size(0);
    int kernel_size = kernel_size_d * kernel_size_h * kernel_size_w;
    int D_out = (D_in - 1) * stride_d + kernel_size_d - 2 * padding_d + output_padding_d;
    int H_out = (H_in - 1) * stride_h + kernel_size_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_size_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({N, out_channels, D_out, H_out, W_out}, input.options());

    int total_elements = out_channels * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        D_in, H_in, W_in,
        D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_add_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_add_hardswish_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding

        return fused_ops.fused_conv_add_hardswish_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2]
        )