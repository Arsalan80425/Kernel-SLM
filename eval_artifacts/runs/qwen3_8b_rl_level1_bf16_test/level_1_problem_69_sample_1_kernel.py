import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(const float* input, float* output, 
                                      int N, int C_in, int H_in, int W_in,
                                      int C_out, int H_out, int W_out,
                                      int kernel_h, int kernel_w,
                                      int stride_h, int stride_w,
                                      int padding_h, int padding_w,
                                      int output_padding_h, int output_padding_w,
                                      int dilation_h, int dilation_w,
                                      int groups) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = index / (C_out * H_out * W_out);
    int remainder = index % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input channel and group
    int c_in = c_out * C_in / C_out;
    int g = c_out / C_out;
    int c_out_group = c_out % C_out;

    // Calculate input spatial indices
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    // Iterate over kernel positions
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;

            // Calculate input index
            int input_idx = n * C_in * H_in * W_in +
                           c_in * H_in * W_in +
                           h_in * W_in +
                           w_in;
            sum += input[input_idx] * 1.0f; // Assuming no bias
        }
    }

    output[index] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int C_out, 
                                   int kernel_h, int kernel_w,
                                   int stride_h, int stride_w,
                                   int padding_h, int padding_w,
                                   int output_padding_h, int output_padding_w,
                                   int dilation_h, int dilation_w,
                                   int groups) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output dimensions
    int H_out = (H_in + 2*padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2*padding_w - output_padding_w) / stride_w + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Launch kernel
    int num_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int C_out, 
                                   int kernel_h, int kernel_w,
                                   int stride_h, int stride_w,
                                   int padding_h, int padding_w,
                                   int output_padding_h, int output_padding_w,
                                   int dilation_h, int dilation_w,
                                   int groups);
"""

# Compile and load the CUDA extension
conv_transpose2d_cuda = load_inline(
    name='conv_transpose2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, 
                 stride: tuple = (1, 1), padding: tuple = (0, 0), 
                 output_padding: tuple = (0, 0), dilation: tuple = (1, 1), 
                 groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding,
            dilation=dilation, groups=groups, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract parameters from submodule
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        dilation_h, dilation_w = self.conv_transpose2d.dilation
        groups = self.conv_transpose2d.groups
        
        # Get output dimensions from submodule
        H_out = self.conv_transpose2d.output_shape[2]
        W_out = self.conv_transpose2d.output_shape[3]
        
        # Call fused CUDA kernel
        return conv_transpose2d_cuda.conv_transpose2d_cuda(
            x, self.conv_transpose2d.out_channels,
            kernel_h, kernel_w,
            stride_h, stride_w,
            padding_h, padding_w,
            output_padding_h, output_padding_w,
            dilation_h, dilation_w,
            groups
        )