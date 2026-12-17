import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused Conv2d + ReLU + Add CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_add_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_channels,
    int input_height,
    int input_width,
    int output_channels,
    int output_height,
    int output_width,
    int kernel_size,
    int stride,
    int padding,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_height * output_width) return;

    // Calculate 4D indices
    int b = idx / (output_channels * output_height * output_width);
    int c_out = (idx / (output_height * output_width)) % output_channels;
    int h_out = (idx / output_width) % output_height;
    int w_out = idx % output_width;

    // Calculate input window start positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_start + i;
            int w_in = w_start + j;
            if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                int c_in = (c_out + i * input_channels) % input_channels;
                sum += input[b * input_channels * input_height * input_width + 
                            c_in * input_height * input_width + 
                            h_in * input_width + 
                            w_in] * weight[c_out * input_channels + c_in];
            }
        }
    }

    sum = fmaxf(sum, 0.0f) + bias[c_out];
    output[idx] = sum;
}

torch::Tensor fused_conv_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int output_channels = weight.size(0);
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, output_height, output_width}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu_add_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        input_height,
        input_width,
        output_channels,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_relu_add_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )