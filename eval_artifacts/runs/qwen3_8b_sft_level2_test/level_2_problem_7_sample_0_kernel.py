import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused 3D convolution, activations, and bias
source = """
#include <torch/extension.h>

__global__ void conv_activation_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int C_out, int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int d_end = d_start + kernel_d * dilation_d;
        int h_end = h_start + kernel_h * dilation_h;
        int w_end = w_start + kernel_w * dilation_w;

        for (int dd = d_start; dd < d_end; dd += dilation_d) {
            for (int dh = h_start; dh < h_end; dh += dilation_h) {
                for (int dw = w_start; dw < w_end; dw += dilation_w) {
                    if (dd >= 0 && dd < D_in && dh >= 0 && dh < H_in && dw >= 0 && dw < W_in) {
                        int input_idx = n * C_in * D_in * H_in * W_in +
                                        c_in * D_in * H_in * W_in +
                                        dd * H_in * W_in +
                                        dh * W_in +
                                        dw;
                        sum += input[input_idx] * weight[c_in * C_out + c_out];
                    }
                }
            }
        }
    }

    float val = sum;
    val = fmaxf(val, 0.0f); // ReLU
    val = fmaxf(val * 0.01f, val); // LeakyReLU
    val = 0.5f * (val + tanhf(val)); // GELU
    val = 1.0f / (1.0f + expf(-val)); // Sigmoid
    val += bias[c_out];

    output[idx] = val;
}

torch::Tensor conv_activation_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = (D_in + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_activation_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        C_out, D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_activation_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w
);
"""

# Load the CUDA extension
conv_activation_cuda = load_inline(
    name='conv_activation_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_activation_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        dilation = self.conv.dilation

        return conv_activation_cuda.conv_activation_bias_cuda(
            x,
            self.conv.weight,
            self.bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            dilation[0], dilation[1], dilation[2]
        )