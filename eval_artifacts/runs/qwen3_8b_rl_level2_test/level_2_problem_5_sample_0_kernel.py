import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + bias + tanh
source = """
#include <torch/extension.h>

__global__ void conv_transpose_bias_tanh_kernel(
    const float* input,
    float* output,
    const float* bias,
    int input_batch,
    int input_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int output_batch,
    int output_channels,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_batch * output_channels * output_height * output_width) return;

    // Calculate output indices
    int n = idx / (output_channels * output_height * output_width);
    int c = (idx / (output_height * output_width)) % output_channels;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input window start positions
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    // Initialize sum
    float sum = 0.0f;

    // Iterate over kernel window
    for (int kh = 0; kh < kernel_size; ++kh) {
        int input_h = input_h_start + kh;
        if (input_h < 0 || input_h >= input_height) continue;
        
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_w = input_w_start + kw;
            if (input_w < 0 || input_w >= input_width) continue;
            
            // Calculate input channel index
            int input_c = (c + (kh + kw) / 2) % input_channels;
            
            // Get input value
            int input_idx = n * input_channels * input_height * input_width +
                            input_c * input_height * input_width +
                            input_h * input_width +
                            input_w;
            float val = input[input_idx];
            
            // Accumulate sum
            sum += val;
        }
    }

    // Apply bias and tanh
    output[idx] = tanhf(sum - bias[c]);
}

torch::Tensor conv_transpose_bias_tanh_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    // Calculate output dimensions
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    
    int output_channels = bias.size(0);
    int output_height = (input_height + 2 * padding - output_padding) / stride + 1;
    int output_width = (input_width + 2 * padding - output_padding) / stride + 1;
    
    auto output = torch::empty({input_batch, output_channels, output_height, output_width}, input.options());
    
    // Launch kernel
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose_bias_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input_batch,
        input_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        output_padding,
        output.size(0),
        output_channels,
        output_height,
        output_width
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_bias_tanh_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_bias_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_ext.conv_transpose_bias_tanh_cuda(
            x,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )