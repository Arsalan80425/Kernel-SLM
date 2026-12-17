import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d + LayerNorm + GELU + scaling
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_layer_norm_gelu_kernel(
    const float* input, float* output,
    const float* weight, const float* bias,
    float eps, float scaling_factor,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    bool has_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Compute output 5D indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Compute input spatial coordinates (d_in, h_in, w_in)
    int d_in = d_out * stride_d - padding_d;
    int h_in = h_out * stride_h - padding_h;
    int w_in = w_out * stride_w - padding_w;

    // Apply ConvTranspose3d with stride and padding
    int sum = 0;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        int d_in_start = d_in + kd;
        if (d_in_start < 0 || d_in_start >= D_in) continue;
        for (int kh = 0; kh < kernel_size_h; ++kh) {
            int h_in_start = h_in + kh;
            if (h_in_start < 0 || h_in_start >= H_in) continue;
            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int w_in_start = w_in + kw;
                if (w_in_start < 0 || w_in_start >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                              (d_in_start) * H_in * W_in +
                              (h_in_start) * W_in +
                              w_in_start;
                sum += input[input_idx];
            }
        }
    }

    // Compute mean and variance for LayerNorm
    float mean = sum / (kernel_size_d * kernel_size_h * kernel_size_w);
    float var = sum * sum / (kernel_size_d * kernel_size_h * kernel_size_w) - mean * mean;

    // Apply LayerNorm
    float inv_std = 1.0f / sqrtf(var + eps);
    float normalized = (sum - mean) * inv_std;

    // Apply GELU and scaling
    float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
    output[idx] = gelu * scaling_factor;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    bool has_bias
) {
    auto input_shape = input.sizes();
    auto weight_shape = weight.sizes();
    auto bias_shape = bias.sizes();

    int N = input_shape[0];
    int C_in = input_shape[1];
    int D_in = input_shape[2];
    int H_in = input_shape[3];
    int W_in = input_shape[4];

    int C_out = weight_shape[0];
    int kernel_size = kernel_size_d * kernel_size_h * kernel_size_w;

    auto output_shape = {N, C_out, D_in * stride_d - 2 * padding_d, H_in * stride_h - 2 * padding_h, W_in * stride_w - 2 * padding_w};
    auto output = torch::empty(output_shape, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_layer_norm_gelu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        eps,
        scaling_factor,
        N, C_in, D_in, H_in, W_in,
        C_out, output_shape[2], output_shape[3], output_shape[4],
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        has_bias
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    bool has_bias
);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.empty(0),
            self.layer_norm.eps,
            self.scaling_factor,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.kernel_size[2],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.stride[2],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.padding[2],
            self.conv_transpose.bias is not None
        )