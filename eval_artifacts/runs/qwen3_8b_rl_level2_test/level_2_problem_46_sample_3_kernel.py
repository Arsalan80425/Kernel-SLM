import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, tanh, and average pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_ops_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int kernel_size,
    float subtract1,
    float subtract2,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = N * C_out * H_out * W_out;
    if (index >= total_output_elements) return;

    // Calculate output indices
    int n = index / (C_out * H_out * W_out);
    int remainder = index % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input spatial window
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh * dilation_h;
            int w_in = w_start + kw * dilation_w;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[kh * kernel_size + kw];
            }
        }
    }

    // Apply operations
    float val = sum - subtract1;
    val = tanhf(val);
    val = val - subtract2;
    output[index] = val / kernel_size;
}

torch::Tensor fused_conv_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    float subtract1,
    float subtract2,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * pad_h - dilation_h * (kernel_size - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - dilation_w * (kernel_size - 1) - 1) / stride_w + 1;

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size,
        subtract1, subtract2,
        pad_h, pad_w,
        stride_h, stride_w,
        dilation_h, dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    float subtract1,
    float subtract2,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w
);
"""

# Load the CUDA extension
fused_ops_cuda = load_inline(
    name='fused_ops_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        return fused_ops_cuda.fused_conv_ops_cuda(
            x,
            self.conv.weight,
            self.conv.kernel_size[0],
            self.subtract1_value,
            self.subtract2_value,
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.dilation[0],
            self.conv.dilation[1]
        )