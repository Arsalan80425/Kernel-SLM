import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(const float* input, float* output, int batch_size, int in_channels, int out_channels, 
                                        int kernel_size, int stride, int padding, int dilation, int input_depth, 
                                        int input_height, int input_width, int output_depth, int output_height, 
                                        int output_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int b = idx / (out_channels * output_depth * output_height * output_width);
    int remainder = idx % (out_channels * output_depth * output_height * output_width);
    int c = remainder / (output_depth * output_height * output_width);
    remainder %= (output_depth * output_height * output_width);
    int d_out = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    // Calculate input window start positions
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Apply dilation
    d_in_start += (kernel_size - 1) * dilation;
    h_in_start += (kernel_size - 1) * dilation;
    w_in_start += (kernel_size - 1) * dilation;

    // Ensure window is within bounds
    if (d_in_start < 0 || d_in_start >= input_depth || 
        h_in_start < 0 || h_in_start >= input_height || 
        w_in_start < 0 || w_in_start >= input_width) return;

    // Calculate sum
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start - kd * dilation;
        if (d_in < 0 || d_in >= input_depth) continue;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start - kh * dilation;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start - kw * dilation;
                if (w_in < 0 || w_in >= input_width) continue;
                sum += input[b * in_channels * input_depth * input_height * input_width + 
                            c * input_depth * input_height * input_width + 
                            d_in * input_height * input_width + 
                            h_in * input_width + 
                            w_in];
            }
        }
    }

    // Write output
    int output_idx = b * out_channels * output_depth * output_height * output_width + 
                     c * output_depth * output_height * output_width + 
                     d_out * output_height * output_width + 
                     h_out * output_width + 
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int out_channels, int kernel_size, int stride, int padding, int dilation) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    // Calculate output dimensions
    int output_depth = (input_depth - 1) * stride + kernel_size - 2 * padding;
    int output_height = (input_height - 1) * stride + kernel_size - 2 * padding;
    int output_width = (input_width - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels, kernel_size, stride, padding, dilation,
        input_depth, input_height, input_width, output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int out_channels, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), 
                                                  stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(x, self.conv_transpose3d.out_channels, 
                                                      self.conv_transpose3d.kernel_size[0], 
                                                      self.conv_transpose3d.stride, 
                                                      self.conv_transpose3d.padding, 
                                                      self.conv_transpose3d.dilation)