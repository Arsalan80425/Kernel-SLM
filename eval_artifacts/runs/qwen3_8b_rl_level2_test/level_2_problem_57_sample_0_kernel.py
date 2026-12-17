import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + ReLU + HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int kernel_size,
    int output_height,
    int output_width,
    int input_height,
    int input_width,
    int stride_h,
    int stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * in_channels * output_height * output_width;
    if (idx >= total_elements) return;

    // Calculate 4D output indices
    int n = idx / (in_channels * output_height * output_width);
    int remaining = idx % (in_channels * output_height * output_width);
    int c = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    // Calculate input window start positions
    int start_h = h * stride_h - kernel_size / 2;
    int start_w = w * stride_w - kernel_size / 2;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = start_h + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = start_w + kw;
            if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                int input_idx = n * in_channels * input_height * input_width +
                               c * input_height * input_width +
                               h_in * input_width +
                               w_in;
                sum += input[input_idx];
            }
        }
    }

    sum += bias[c];
    sum *= weight[c];

    // Apply ReLU and HardSwish
    float relu_val = fmaxf(0.0f, sum);
    float hardswish = relu_val * fminf(fmaxf((relu_val + 3.0f) / 6.0f, 0.0f), 1.0f);

    output[idx] = hardswish;
}

torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride_h,
    int stride_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_height = (input_height - kernel_size) / stride_h + 1;
    int output_width = (input_width - kernel_size) / stride_w + 1;

    auto output = torch::empty({batch_size, in_channels, output_height, output_width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        kernel_size,
        output_height,
        output_width,
        input_height,
        input_width,
        stride_h,
        stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        return fused_ops.fused_conv_relu_hardswish_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            kernel_size, 
            stride_h, 
            stride_w
        )