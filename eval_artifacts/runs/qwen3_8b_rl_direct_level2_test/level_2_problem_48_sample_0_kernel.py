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
    const float* scaling_factor, const float* bias_param, int B, int C_out_total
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
                int c_in = c_out * C_in / C_out_total;
                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx] * weight[c_out * C_in * kernel_D * kernel_H * kernel_W +
                                                kd * kernel_H * kernel_W +
                                                kh * kernel_W +
                                                kw];
            }
        }
    }

    // Apply scaling, tanh, bias, and sigmoid
    float scaled = sum * scaling_factor[c_out * B];
    float tanh_val = tanhf(scaled);
    float biased = tanh_val * bias_param[c_out * B];
    float sigmoid_val = 1.0f / (1.0f + expf(-biased));
    output[idx] = sigmoid_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scaling_factor, torch::Tensor bias_param,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    int dilation_D, int dilation_H, int dilation_W
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Get output dimensions
    int C_out = weight.size(0);
    int D_out = (D_in + 2 * padding_D - dilation_D * (kernel_D - 1) - 1) / stride_D + 1;
    int H_out = (H_in + 2 * padding_H - dilation_H * (kernel_H - 1) - 1) / stride_H + 1;
    int W_out = (W_in + 2 * padding_W - dilation_W * (kernel_W - 1) - 1) / stride_W + 1;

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
        C_out, D_out, H_out, W_out,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        dilation_D, dilation_H, dilation_W,
        scaling_factor.const_data_ptr<float>(),
        bias_param.const_data_ptr<float>(),
        bias.size(0), C_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scaling_factor, torch::Tensor bias_param,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    int dilation_D, int dilation_H, int dilation_W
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
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_D, kernel_H, kernel_W = self.conv.kernel_size
        stride_D, stride_H, stride_W = self.conv.stride
        padding_D, padding_H, padding_W = self.conv.padding
        dilation_D, dilation_H, dilation_W = self.conv.dilation

        return fused_ops.fused_ops_cuda(
            x, self.conv.weight, self.conv.bias,
            self.scaling_factor, self.bias,
            kernel_D, kernel_H, kernel_W,
            stride_D, stride_H, stride_W,
            padding_D, padding_H, padding_W,
            dilation_D, dilation_H, dilation_W
        )