import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, HardSwish, and ReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_hardswish_relu_kernel(
    const float* input, const float* weight, float* output,
    int batch_size, int in_channels, int out_channels,
    int input_h, int input_w,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * input_h * input_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * input_h * input_w);
    int remaining = idx % (out_channels * input_h * input_w);
    int c_out = remaining / (input_h * input_w);
    remaining %= (input_h * input_w);
    int h_out = remaining / input_w;
    int w_out = remaining % input_w;

    // Calculate input window start positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh;
        if (h_in < 0 || h_in >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw;
            if (w_in < 0 || w_in >= input_w) continue;
            
            int input_idx = n * in_channels * input_h * input_w +
                           c_out * input_h * input_w +
                           h_in * input_w +
                           w_in;
            sum += input[input_idx] * weight[kh * kernel_w + kw];
        }
    }

    float val = sum * 0.08f * (sum + 3.0f) * (sum > 0.0f);
    output[idx] = val > 0.0f ? val : 0.0f;
}

torch::Tensor fused_conv_hardswish_relu_cuda(
    torch::Tensor input, torch::Tensor weight,
    int stride_h, int stride_w,
    int padding_h, int padding_w) {

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int out_channels = weight.size(0);

    auto output = torch::empty({batch_size, out_channels, input_h, input_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_hardswish_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_h, input_w,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_hardswish_relu_cuda(
    torch::Tensor input, torch::Tensor weight,
    int stride_h, int stride_w,
    int padding_h, int padding_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_hardswish_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # Get kernel parameters from conv layer
        kernel_size = self.conv.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        
        # Ensure all parameters are scalar values
        kernel_h = kernel_size[0] if isinstance(kernel_size, tuple) else kernel_size
        kernel_w = kernel_size[1] if isinstance(kernel_size, tuple) else kernel_size
        stride_h = stride[0] if isinstance(stride, tuple) else stride
        stride_w = stride[1] if isinstance(stride, tuple) else stride
        padding_h = padding[0] if isinstance(padding, tuple) else padding
        padding_w = padding[1] if isinstance(padding, tuple) else padding

        return fused_ops.fused_conv_hardswish_relu_cuda(
            x, self.conv.weight,
            stride_h, stride_w,
            padding_h, padding_w
        )