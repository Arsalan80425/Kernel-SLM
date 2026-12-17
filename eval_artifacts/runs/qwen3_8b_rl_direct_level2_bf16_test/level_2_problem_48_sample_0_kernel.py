import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + scaling + tanh + bias + sigmoid
source = """
#include <torch/extension.h>

__global__ void fused_conv_ops_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out, int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W, int padding_D, int padding_H, int padding_W,
    int dilation_D, int dilation_H, int dilation_W,
    const float* scaling_factor, const float* scaling_bias,
    int scaling_factor_size, int scaling_bias_size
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

    // Calculate input window start indices
    int d_in_start = d_out * stride_D - padding_D;
    int h_in_start = h_out * stride_H - padding_H;
    int w_in_start = w_out * stride_W - padding_W;

    // Apply dilation
    d_in_start += (d_out - 1) * dilation_D;
    h_in_start += (h_out - 1) * dilation_H;
    w_in_start += (w_out - 1) * dilation_W;

    // Conv3d computation
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        int d_in = d_in_start + kd * dilation_D;
        if (d_in < 0 || d_in >= D_in) continue;
        for (int kh = 0; kh < kernel_H; ++kh) {
            int h_in = h_in_start + kh * dilation_H;
            if (h_in < 0 || h_in >= H_in) continue;
            for (int kw = 0; kw < kernel_W; ++kw) {
                int w_in = w_in_start + kw * dilation_W;
                if (w_in < 0 || w_in >= W_in) continue;

                // Calculate input channel index
                int c_in = c_out * weight_stride_c_in + kd * weight_stride_kd + kh * weight_stride_kh + kw * weight_stride_kw;

                // Calculate input position
                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                // Apply scaling factor and bias
                float scaled = input[input_idx] * scaling_factor[c_out];
                scaled = fmaxf(-1.0f, fminf(scaled, 1.0f));  // Clamp before tanh
                scaled = tanhf(scaled);
                scaled *= scaling_bias[c_out];

                sum += scaled * weight[c_out * weight_stride_c_out + kd * weight_stride_kd + kh * weight_stride_kh + kw * weight_stride_kw];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_conv_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scaling_factor, torch::Tensor scaling_bias,
    int kernel_size, int stride, int padding, int dilation
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Get weight dimensions
    int C_out = weight.size(0);
    int kernel_D = kernel_size[0];
    int kernel_H = kernel_size[1];
    int kernel_W = kernel_size[2];
    int weight_stride_c_out = weight.stride(0);
    int weight_stride_kd = weight.stride(1);
    int weight_stride_kh = weight.stride(2);
    int weight_stride_kw = weight.stride(3);
    int weight_stride_c_in = weight.stride(1);

    // Calculate output dimensions
    int D_out = (D_in + 2 * padding[0] - dilation[0] * (kernel_D - 1) - kernel_D) / stride + 1;
    int H_out = (H_in + 2 * padding[1] - dilation[1] * (kernel_H - 1) - kernel_H) / stride + 1;
    int W_out = (W_in + 2 * padding[2] - dilation[2] * (kernel_W - 1) - kernel_W) / stride + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // Launch kernel
    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out, kernel_D, kernel_H, kernel_W,
        stride, padding[0], padding[1], padding[2], dilation[0], dilation[1], dilation[2],
        scaling_factor.const_data_ptr<float>(),
        scaling_bias.const_data_ptr<float>(),
        scaling_factor.numel(),
        scaling_bias.numel()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scaling_factor, torch::Tensor scaling_bias,
    std::vector<int64_t> kernel_size, int stride, std::vector<int64_t> padding, std::vector<int64_t> dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = list(self.conv.kernel_size)
        stride = self.conv.stride
        padding = list(self.conv.padding)
        dilation = list(self.conv.dilation)
        return fused_ops.fused_conv_ops_cuda(
            x, self.conv.weight, self.conv.bias,
            self.scaling_factor, self.bias,
            kernel_size, stride, padding, dilation
        )