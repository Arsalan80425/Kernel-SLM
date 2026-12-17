import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Add + HardSwish
source = """
#include <torch/extension.h>

__global__ void conv_transpose_add_hardswish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * D_out * H_out * W_out);
    int remainder = idx % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    // Apply dilation
    int d_in_end = d_in_start + kernel_d * dilation_d;
    int h_in_end = h_in_start + kernel_h * dilation_h;
    int w_in_end = w_in_start + kernel_w * dilation_w;

    // Compute sum of input elements
    float sum_input = 0.0f;
    for (int d_in = d_in_start; d_in < d_in_end; d_in += dilation_d) {
        for (int h_in = h_in_start; h_in < h_in_end; h_in += dilation_h) {
            for (int w_in = w_in_start; w_in < w_in_end; w_in += dilation_w) {
                int input_idx = n * C * D * H * W + c * D * H * W + d_in * H * W + h_in * W + w_in;
                sum_input += input[input_idx];
            }
        }
    }

    // Compute sum of weight elements
    float sum_weight = 0.0f;
    for (int i = 0; i < kernel_d; ++i) {
        for (int j = 0; j < kernel_h; ++j) {
            for (int k = 0; k < kernel_w; ++k) {
                int weight_idx = c * kernel_d * kernel_h * kernel_w + i * kernel_h * kernel_w + j * kernel_w + k;
                sum_weight += weight[weight_idx];
            }
        }
    }

    // Compute output value
    float val = sum_input * sum_weight + bias[c];
    val = val * (val + 3.0f) * (val > 0.0f ? 1.0f : 0.0f) / 6.0f;

    // Write to output
    int output_idx = n * C * D_out * H_out * W_out + c * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = val;
}

torch::Tensor conv_transpose_add_hardswish_cuda(
    torch::Tensor input, torch::Tensor add_input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int dilation_d, int dilation_h, int dilation_w
) {
    // Get output dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int D_out = (D + 2 * padding_d - output_padding_d) / stride_d;
    int H_out = (H + 2 * padding_h - output_padding_h) / stride_h;
    int W_out = (W + 2 * padding_w - output_padding_w) / stride_w;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        dilation_d, dilation_h, dilation_w,
        D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_add_hardswish_cuda(
    torch::Tensor input, torch::Tensor add_input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int dilation_d, int dilation_h, int dilation_w
);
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

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        dilation = self.conv_transpose.dilation

        return conv_ext.conv_transpose_add_hardswish_cuda(
            x, self.conv_transpose.weight, self.bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2],
            dilation[0], dilation[1], dilation[2]
        )