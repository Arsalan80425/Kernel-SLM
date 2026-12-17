import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + LeakyReLU + Mul + LeakyReLU + MaxPool3d
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_leaky_relu_mul_leaky_relu_maxpool3d_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float negative_slope) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    int d_in_end = d_in_start + kernel_d + output_padding_d;
    int h_in_end = h_in_start + kernel_h + output_padding_h;
    int w_in_end = w_in_start + kernel_w + output_padding_w;

    float max_val = -INFINITY;
    for (int d_in = d_in_start; d_in < d_in_end; ++d_in) {
        for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
            for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_out * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    float val = input[input_idx];
                    val = val * bias[c_out] + weight[c_out * C_in * kernel_d * kernel_h * kernel_w +
                                                    (d_in - d_in_start) * kernel_h * kernel_w +
                                                    (h_in - h_in_start) * kernel_w +
                                                    (w_in - w_in_start)];
                    val = val > 0 ? val : val * negative_slope;
                    max_val = fmaxf(max_val, val);
                }
            }
        }
    }

    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = max_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float negative_slope) {

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = (D_in - padding_d - output_padding_d) / stride_d + 1;
    int H_out = (H_in - padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in - padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_leaky_relu_mul_leaky_relu_maxpool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        negative_slope
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             int kernel_d, int kernel_h, int kernel_w,
                             int stride_d, int stride_h, int stride_w,
                             int padding_d, int padding_h, int padding_w,
                             int output_padding_d, int output_padding_h, int output_padding_w,
                             float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.max_pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose.stride
        padding_d, padding_h, padding_w = self.conv_transpose.padding
        output_padding_d, output_padding_h, output_padding_w = self.conv_transpose.output_padding
        negative_slope = self.leaky_relu.negative_slope

        return fused_ops.fused_ops_cuda(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            output_padding_d, output_padding_h, output_padding_w,
            negative_slope
        )