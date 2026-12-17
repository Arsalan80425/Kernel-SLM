import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int dilation_h, int dilation_w,
    int H_out, int W_out, int H_in, int W_in) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * H_out * W_out) return;

    int b = index / (out_channels * H_out * W_out);
    int rem = index % (out_channels * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = start_h + kh * dilation_h;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = start_w + kw * dilation_w;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = b * in_channels * H_in * W_in +
                                c_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                int weight_idx = c_out * in_channels * kernel_h * kernel_w +
                                 c_in * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;

                float val = input[input_idx] * weight[weight_idx];

                if (bias) val += bias[c_out];

                sum += val;
            }
        }
    }

    output[index] = sum;
}

torch::Tensor fused_op(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int stride_h = input.stride(2);
    int stride_w = input.stride(3);
    int padding_h = input.padding(2);
    int padding_w = input.padding(3);
    int dilation_h = input.dilation(2);
    int dilation_w = input.dilation(3);

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = batch_size * out_channels * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), batch_size, in_channels, out_channels,
        kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
        dilation_h, dilation_w, H_out, W_out, H_in, W_in
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_conv_transpose = load_inline(
    name='fused_conv_transpose',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv_transpose.fused_op(x, self.conv_transpose2d.weight, self.conv_transpose2d.bias)