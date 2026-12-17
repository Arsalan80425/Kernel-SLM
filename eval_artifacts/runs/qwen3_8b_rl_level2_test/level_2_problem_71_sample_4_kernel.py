import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + Div + LeakyReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_div_leaky_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    int M_in, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    float divisor,
    float negative_slope,
    float* output
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = M_in * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Compute output indices
    int M_out = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int C_out_idx = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int H_out_idx = remainder / W_out;
    int W_out_idx = remainder % W_out;

    // Calculate input window positions
    int h_start = H_out_idx * stride_h - (kernel_h - 1) / 2;
    int w_start = W_out_idx * stride_w - (kernel_w - 1) / 2;

    float sum = 0.0f;
    for (int h = 0; h < kernel_h; ++h) {
        int h_input = h_start + h;
        if (h_input < 0 || h_input >= H_in) continue;
        for (int w = 0; w < kernel_w; ++w) {
            int w_input = w_start + w;
            if (w_input < 0 || w_input >= W_in) continue;
            int c_in = C_out_idx;
            int input_idx = M_out * C_in * H_in * W_in + c_in * H_in * W_in + h_input * W_in + w_input;
            sum += input[input_idx];
        }
    }

    // Apply bias and operations
    sum += bias[C_out_idx];
    sum /= divisor;
    output[idx] = (sum > 0.0f) ? sum : negative_slope * sum;
}

torch::Tensor fused_conv_div_leaky_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int M_in = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in - kernel_h) / stride_h + 1;
    int W_out = (W_in - kernel_w) / stride_w + 1;

    auto output = torch::empty({M_in, C_out, H_out, W_out}, input.options());
    int total_elements = M_in * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_div_leaky_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        M_in, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        1.0f / bias.size(0),  // divisor
        0.01f,                // negative_slope
        output.mutable_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_div_leaky_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_div_leaky_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_div_leaky_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1]
        )