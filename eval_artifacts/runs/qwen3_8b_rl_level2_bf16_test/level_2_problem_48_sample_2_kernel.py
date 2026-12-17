import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + scaling + tanh + bias + sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_conv_act_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* scaling_factor,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding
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

    int input_d_start = d_out * stride - padding;
    int input_h_start = h_out * stride - padding;
    int input_w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d < 0 || input_d >= D_in) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= H_in) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                               (c_in) * D_in * H_in * W_in +
                               input_d * H_in * W_in +
                               input_h * W_in +
                               input_w;

                sum += input[input_idx] * weight[kd * kernel_size * kernel_size + kh * kernel_size + kw];
            }
        }
    }

    sum = sum * scaling_factor[c_out] + bias[c_out];
    float tanh_val = tanhf(sum);
    output[idx] = tanh_val * sigmoid(tanh_val);
}

torch::Tensor fused_conv_act_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor scaling_factor
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_size = weight.size(1);
    int stride = kernel_size;
    int padding = kernel_size / 2;

    int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_act_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_act_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_act_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_act_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.scaling_factor
        )