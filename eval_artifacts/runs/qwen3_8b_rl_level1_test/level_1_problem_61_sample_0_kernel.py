```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(const float* input, float* output, 
                                        int input_channels, int output_channels,
                                        int kernel_d, int kernel_h, int kernel_w,
                                        int stride_d, int stride_h, int stride_w,
                                        int padding_d, int padding_h, int padding_w,
                                        int output_padding_d, int output_padding_h, int output_padding_w,
                                        int batch_size, int input_depth, int input_height, int input_width,
                                        int output_depth, int output_height, int output_width) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_depth * output_height * output_width) {
        return;
    }

    // Calculate 5D indices
    int b = idx / (output_channels * output_depth * output_height * output_width);
    int remaining = idx % (output_channels * output_depth * output_height * output_width);
    int c = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input indices
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= input_depth) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= input_width) continue;

                int input_idx = b * input_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h_in * input_width +
                                w_in;

                sum += input[input_idx];
            }
        }
    }

    int output_idx = b * output_channels * output_depth * output_height * output_width +
                     c * output_depth * output_height * output_width +
                     d_out * output_height * output_width +
                     h_out * output_width +
                     w_out;

    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int output_channels, 
                                   int kernel_d, int kernel_h, int kernel_w,
                                   int stride_d, int stride_h, int stride_w,
                                   int padding_d, int padding_h, int padding_w,
                                   int output_padding_d, int output_padding_h, int output_padding_w) {
    
    auto input_channels = input.size(1);
    auto batch_size = input.size(0);
    auto input_depth = input.size(2);
    auto input_height = input.size(3);
    auto input_width = input.size(4);

    auto output_depth = (input_depth - 1) * stride_d + kernel_d - 2 * padding_d + output_padding_d;
    auto output_height = (input_height - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    auto output_width = (input_width - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({batch_size, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        batch_size,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int output_channels, 
                                   int kernel_d, int kernel_h, int kernel_w,
                                   int stride_d, int stride_h, int stride_w,
                                   int padding_d, int padding_h, int padding_w,
                                   int output_padding_d, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), 
                                                  stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.out_channels,
            self.conv_transpose3d.kernel_size