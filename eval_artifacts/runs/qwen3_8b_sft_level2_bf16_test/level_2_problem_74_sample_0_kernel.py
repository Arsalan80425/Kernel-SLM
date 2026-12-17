import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused 3D ConvTranspose + LeakyReLU + ElementWiseMul + LeakyReLU + MaxPool
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_leaky_relu_mul_leaky_relu_maxpool3d_kernel(
    const float* input, const float* weight, const float* multiplier, float* output,
    int N, int C_in, int D_in, H_in, W_in,
    int C_out, int kernel_d, kernel_h, kernel_w,
    int stride_d, stride_h, stride_w,
    int padding_d, padding_h, padding_w,
    int output_padding_d, output_padding_h, output_padding_w,
    int D_out, H_out, W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate output dimensions
    int d_in = (d_out - output_padding_d - (kernel_d - 1) * stride_d - 2 * padding_d) / stride_d + 1;
    int h_in = (h_out - output_padding_h - (kernel_h - 1) * stride_h - 2 * padding_h) / stride_h + 1;
    int w_in = (w_out - output_padding_w - (kernel_w - 1) * stride_w - 2 * padding_w) / stride_w + 1;

    // Calculate input window
    int start_d = d_out * stride_d - output_padding_d - padding_d;
    int start_h = h_out * stride_h - output_padding_h - padding_h;
    int start_w = w_out * stride_w - output_padding_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in_window = start_d + kd;
                int h_in_window = start_h + kh;
                int w_in_window = start_w + kw;
                
                if (d_in_window >= 0 && d_in_window < D_in &&
                    h_in_window >= 0 && h_in_window < H_in &&
                    w_in_window >= 0 && w_in_window < W_in) {
                    
                    int input_idx = n * C_in * D_in * H_in * W_in +
                                   c_out * D_in * H_in * W_in +
                                   d_in_window * H_in * W_in +
                                   h_in_window * W_in +
                                   w_in_window;
                    
                    sum += input[input_idx] * weight[kd * kernel_h * kernel_w + kh * kernel_w + kw];
                }
            }
        }
    }

    float val = sum * multiplier[c_out];
    val = val > 0 ? val : val * 0.2f;
    val = val > 0 ? val : val * 0.2f;

    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor multiplier,
                             int kernel_d, int kernel_h, int kernel_w,
                             int stride_d, int stride_h, int stride_w,
                             int padding_d, int padding_h, int padding_w,
                             int output_padding_d, int output_padding_h, int output_padding_w) {
    auto sizes = input.sizes();
    int N = sizes[0];
    int C_in = sizes[1];
    int D_in = sizes[2];
    int H_in = sizes[3];
    int W_in = sizes[4];

    int C_out = multiplier.size(0);
    int D_out = (D_in - output_padding_d - (kernel_d - 1) * stride_d - 2 * padding_d) / stride_d + 1;
    int H_out = (H_in - output_padding_h - (kernel_h - 1) * stride_h - 2 * padding_h) / stride_h + 1;
    int W_out = (W_in - output_padding_w - (kernel_w - 1) * stride_w - 2 * padding_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_leaky_relu_mul_leaky_relu_maxpool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor multiplier,
                             int kernel_d, int kernel_h, int kernel_w,
                             int stride_d, int stride_h, int stride_w,
                             int padding_d, int padding_h, int padding_w,
                             int output_padding_d, int output_padding_h, int output_padding_w);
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
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding

        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.multiplier,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2]
        )