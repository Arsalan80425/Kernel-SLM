import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + scaling + tanh + bias + sigmoid
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>

__global__ void fused_kernel(const float* input, const float* weight, const float* scaling, const float* bias, float* output,
                             int C_in, int C_out, int D_in, int H_in, int W_in, int kernel_D, int kernel_H, int kernel_W,
                             int stride_D, int stride_H, int stride_W, int padding_D, int padding_H, int padding_W,
                             int dilation_D, int dilation_H, int dilation_W, int N, int C_out_total, int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out_total * D_out * H_out * W_out) return;

    int n = idx / (C_out_total * D_out * H_out * W_out);
    int remainder = idx % (C_out_total * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int d_start = d_out * stride_D - padding_D;
    int h_start = h_out * stride_H - padding_H;
    int w_start = w_out * stride_W - padding_W;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int input_d_start = d_start + c_in * dilation_D;
        int input_h_start = h_start + c_in * dilation_H;
        int input_w_start = w_start + c_in * dilation_W;

        for (int kd = 0; kd < kernel_D; ++kd) {
            int input_d = input_d_start + kd * dilation_D;
            if (input_d < 0 || input_d >= D_in) continue;

            for (int kh = 0; kh < kernel_H; ++kh) {
                int input_h = input_h_start + kh * dilation_H;
                if (input_h < 0 || input_h >= H_in) continue;

                for (int kw = 0; kw < kernel_W; ++kw) {
                    int input_w = input_w_start + kw * dilation_W;
                    if (input_w < 0 || input_w >= W_in) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in +
                                   c_in * D_in * H_in * W_in +
                                   input_d * H_in * W_in +
                                   input_h * W_in +
                                   input_w;

                    int weight_idx = c_in * C_out * kernel_D * kernel_H * kernel_W +
                                     c_out * kernel_D * kernel_H * kernel_W +
                                     kd * kernel_H * kernel_W +
                                     kh * kernel_W +
                                     kw;

                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    float scaled = sum * scaling[c_out];
    float tanh_val = tanhf(scaled);
    float final = tanh_val * bias[c_out];
    final = final > 0 ? final : 0.0f;  // Apply sigmoid approximation
    output[idx] = final;
}

torch::Tensor fused_conv_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor scaling, torch::Tensor bias,
                                  int kernel_size, int stride, int padding, int dilation) {
    int C_in = input.size(1);
    int C_out = weight.size(0);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;

    int stride_D = stride;
    int stride_H = stride;
    int stride_W = stride;

    int padding_D = padding;
    int padding_H = padding;
    int padding_W = padding;

    int dilation_D = dilation;
    int dilation_H = dilation;
    int dilation_W = dilation;

    int N = input.size(0);
    int C_out_total = C_out;
    int D_out = (D_in + 2 * padding - dilation * (kernel_D - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (kernel_H - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_W - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C_out_total, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out_total * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        scaling.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        C_in, C_out, D_in, H_in, W_in, kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W, padding_D, padding_H, padding_W,
        dilation_D, dilation_H, dilation_W, N, C_out_total, D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor scaling, torch::Tensor bias,
                                  int kernel_size, int stride, int padding, int dilation);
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
        kernel_size = self.conv.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        dilation = self.conv.dilation
        return fused_ops.fused_conv_ops_cuda(
            x, self.conv.weight, self.scaling_factor, self.bias, kernel_size, stride, padding, dilation
        )