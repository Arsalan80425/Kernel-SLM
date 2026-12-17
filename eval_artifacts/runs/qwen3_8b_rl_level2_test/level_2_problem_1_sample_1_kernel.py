import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + ReLU + AddBias
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_add_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int batch_size,
    int C_in,
    int H_in,
    int W_in,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    // Calculate output coordinates
    int n = idx / (out_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % out_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_start = h_out * stride_h - kh;
        if (h_start < 0 || h_start >= H_in) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_start = w_out * stride_w - kw;
            if (w_start < 0 || w_start >= W_in) continue;

            int c_in = c_out % in_channels;
            int weight_idx = c_out / in_channels * in_channels * kernel_h * kernel_w + c_in * kernel_h * kernel_w + kh * kernel_w + kw;
            sum += input[((n * C_in + c_in) * H_in + h_start) * W_in + w_start] * weight[weight_idx];
        }
    }

    float val = fmaxf(sum, 0.0f);
    output[((n * out_channels + c_out) * H_out + h_out) * W_out + w_out] = val + bias[c_out];
}

torch::Tensor fused_conv_relu_add_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int out_channels = weight.size(0);
    int C_in = in_channels;
    int kernel_h_ = kernel_h;
    int kernel_w_ = kernel_w;
    
    int H_out = (H_in - kernel_h + stride_h) / stride_h;
    int W_out = (W_in - kernel_w + stride_w) / stride_w;
    
    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());
    
    int total_elements = batch_size * out_channels * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_relu_add_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        H_in,
        W_in,
        H_out,
        W_out,
        batch_size,
        C_in,
        H_in,
        W_in,
        H_out,
        W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_add_bias_cuda(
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
    functions=['fused_conv_relu_add_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_relu_add_bias_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1]
        )