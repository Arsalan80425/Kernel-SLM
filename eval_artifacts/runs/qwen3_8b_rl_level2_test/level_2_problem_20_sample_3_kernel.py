```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for optimized ConvTranspose3d and fused operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_add_mul_kernel(
    const float* input, float* output, const float* weight, const float* bias,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into N, C_out, D_out, H_out, W_out
    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input indices for each spatial dimension
    int d_in_start = d_out * stride_d - padding_d - output_padding_d;
    int h_in_start = h_out * stride_h - padding_h - output_padding_h;
    int w_in_start = w_out * stride_w - padding_w - output_padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                int c_in = c_out * kernel_d * kernel_h * kernel_w + kd * kernel_h * kernel_w + kh * kernel_w + kw;
                if (c_in < 0 || c_in >= C_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx] * weight[c_out * C_in * kernel_d * kernel_h * kernel_w + c_in * kernel_d * kernel_h * kernel_w + kd * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    // Add bias and perform fused operations
    sum += bias[c_out];
    float original_x = sum;
    sum = sum * original_x;
    sum = sum + original_x;

    int output_idx = n * C_out * D_out * H_out * W_out +
                    c_out * D_out * H_out * W_out +
                    d_out * H_out * W_out +
                    h_out * W_out +
                    w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int D_out = (D_in - 1) * stride + kernel_d - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_h - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_w - 2 * padding + output_padding;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_add_mul_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        padding, padding, padding,
        output_padding, output_padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],