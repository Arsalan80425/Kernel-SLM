import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused conv transpose, bias subtraction, and tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_sub_tanh_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int C_out,
    int H_in,
    int W_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;
    
    // Compute sum for valid input positions
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in = c_out;
                sum += input[((n * C_in + c_in) * H_in + h_in) * W_in + w_in] * weight[kh * kernel_w + kw];
            }
        }
    }

    // Apply bias and tanh
    output[idx] = tanhf(sum - bias[c_out]);
}

torch::Tensor fused_conv_transpose_sub_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    // Calculate output dimensions
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;
    
    // Create output tensor
    auto output = torch::empty({N, weight.size(0), H_out, W_out}, input.options());
    
    // Launch kernel
    int num_elements = N * weight.size(0) * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_conv_transpose_sub_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        weight.size(0),
        H_in,
        W_in,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        H_out,
        W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_sub_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_sub_tanh_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
    
    def forward(self, x):
        return fused_ops.fused_conv_transpose_sub_tanh_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1]
        )