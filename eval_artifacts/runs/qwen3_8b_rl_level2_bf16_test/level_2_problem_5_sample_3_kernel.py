import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + Subtract + Tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_sub_tanh_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int B, int C, int H, int W, int K, int S, int P, int O,
    int C_out, int H_out, int W_out,
    int input_stride_b, int input_stride_c, int input_stride_h, int input_stride_w,
    int weight_stride_c_in, int weight_stride_c_out, int weight_stride_k, int weight_stride_kh, int weight_stride_kw,
    int bias_stride_c_out,
    int output_stride_b, int output_stride_c, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    int b = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;
    for (int kh = 0; kh < K; ++kh) {
        int h_in_start = h_out * S - P + kh;
        if (h_in_start < 0) continue;
        for (int kw = 0; kw < K; ++kw) {
            int w_in_start = w_out * S - P + kw;
            if (w_in_start < 0) continue;
            if (h_in_start >= H || w_in_start >= W) continue;

            int c_in = c_out;
            int h_in = h_in_start;
            int w_in = w_in_start;

            int input_idx = b * input_stride_b + c_in * input_stride_c + h_in * input_stride_h + w_in * input_stride_w;
            float val = input[input_idx] * weight[c_in * weight_stride_c_in + c_out * weight_stride_c_out + kh * weight_stride_kh + kw * weight_stride_kw];
            sum += val;
        }
    }
    sum -= bias[c_out * bias_stride_c_out];
    output[idx] = tanhf(sum);
}

torch::Tensor fused_conv_transpose_sub_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding,
    int C_out, int H_out, int W_out
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int input_stride_b = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int weight_stride_c_in = weight.stride(1);
    int weight_stride_c_out = weight.stride(0);
    int weight_stride_k = weight.stride(2);
    int weight_stride_kh = weight.stride(3);
    int weight_stride_kw = weight.stride(4);

    int bias_stride_c_out = bias.stride(1);

    int output_stride_b = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    int total_elements = B * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_sub_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W, kernel_size, stride, padding, output_padding,
        C_out, H_out, W_out,
        input_stride_b, input_stride_c, input_stride_h, input_stride_w,
        weight_stride_c_in, weight_stride_c_out, weight_stride_k, weight_stride_kh, weight_stride_kw,
        bias_stride_c_out,
        output_stride_b, output_stride_c, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_sub_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding,
    int C_out, int H_out, int W_out
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_sub_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        output_padding = self.conv_transpose.output_padding[0]
        C_out = self.conv_transpose.out_channels
        H_out = x.size(2) * stride - 2 * padding + output_padding
        W_out = x.size(3) * stride - 2 * padding + output_padding
        return fused_ops.fused_conv_transpose_sub_tanh_cuda(
            x, self.conv_transpose.weight, self.bias,
            kernel_size, stride, padding, output_padding,
            C_out, H_out, W_out
        )