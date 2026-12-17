import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused convolution, min, add, and multiply operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_add_mul_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* conv_output,
    float min_val,
    float scaling,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (H_out * W_out);
    int remaining = idx % (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    float conv_val = conv_output[n * H_out * W_out + h_out * W_out + w_out];

    float min_val_kernel = fminf(conv_val, min_val);
    float add_bias = min_val_kernel + bias[n * H_out * W_out + h_out * W_out + w_out];
    output[idx] = add_bias * scaling;
}

torch::Tensor fused_conv_min_add_mul_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor conv_output,
    float min_val,
    float scaling
) {
    auto output = torch::empty_like(conv_output);
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int stride_h = weight.stride(2);
    int stride_w = weight.stride(3);
    int padding_h = 1;
    int padding_w = 1;
    int dilation_h = 1;
    int dilation_w = 1;
    int H_out = conv_output.size(2);
    int W_out = conv_output.size(3);

    int total_elements = N * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_min_add_mul_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        conv_output.const_data_ptr<float>(),
        min_val,
        scaling,
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        H_in,
        W_in,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_add_mul_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor conv_output,
    float min_val,
    float scaling
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Perform convolution (using PyTorch's conv2d for now)
        conv_output = self.conv(x)
        # Execute fused CUDA kernel for min, add, and multiply
        return fused_ops.fused_conv_min_add_mul_cuda(
            x,
            self.conv.weight,
            self.bias,
            conv_output,
            self.constant_value,
            self.scaling_factor
        )