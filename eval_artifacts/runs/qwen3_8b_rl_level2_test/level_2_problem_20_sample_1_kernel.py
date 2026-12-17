import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D transpose conv + element-wise operations
source = """
#include <torch/extension.h>

__global__ void fused_3d_transpose_conv_kernel(
    const float* input, float* output,
    const float* bias,
    int N, int C, int D, int H, int W,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices
    int d_in = d_out * stride_d - output_padding_d - padding_d;
    int h_in = h_out * stride_h - output_padding_h - padding_h;
    int w_in = w_out * stride_w - output_padding_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in_ = d_in + kd;
                int h_in_ = h_in + kh;
                int w_in_ = w_in + kw;
                if (d_in_ >= 0 && d_in_ < D && h_in_ >= 0 && h_in_ < H && w_in_ >= 0 && w_in_ < W) {
                    int input_idx = n * C * D * H * W + c_out * D * H * W + d_in_ * H * W + h_in_ * W + w_in_;
                    sum += input[input_idx];
                }
            }
        }
    }

    // Apply all operations
    float val = sum + bias[c_out] + sum + (sum * sum) + sum;

    // Write to output
    int output_idx = n * C_out * D_out * H_out * W_out + c_out * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = val;
}

torch::Tensor fused_3d_transpose_conv_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int C_out = bias.size(0);
    int D_out = D * stride_d - output_padding_d - padding_d;
    int H_out = H * stride_h - output_padding_h - padding_h;
    int W_out = W * stride_w - output_padding_w - padding_w;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_3d_transpose_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        N, C, D, H, W,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_3d_transpose_conv_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_3d_transpose_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_3d_transpose_conv_cuda(
            x,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.kernel_size[2],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.stride[2],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.padding[2],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1],
            self.conv_transpose.output_padding[2]
        )