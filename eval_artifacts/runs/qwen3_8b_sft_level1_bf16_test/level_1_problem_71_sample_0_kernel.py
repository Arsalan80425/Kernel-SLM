import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(const float* input, float* output, 
                                       int batch_size, int channels, 
                                       int height_in, int width_in, 
                                       int kernel_size, int stride, 
                                       int padding, int output_padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * height_out * width_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (channels * height_out * width_out);
    int c = (idx / (height_out * width_out)) % channels;
    int h_out = (idx / width_out) % height_out;
    int w_out = idx % width_out;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_out * stride - kh + padding;
        if (h_in < 0 || h_in >= height_in) continue;
        
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_out * stride - kw + padding;
            if (w_in < 0 || w_in >= width_in) continue;
            
            int input_idx = n * channels * height_in * width_in + 
                           c * height_in * width_in + 
                           h_in * width_in + 
                           w_in;
            sum += input[input_idx];
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, 
                                   int stride, int padding, int output_padding) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);

    int height_out = (height_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int width_out = (width_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, channels, height_out, width_out}, input.options());

    int total_elements = batch_size * channels * height_out * width_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, channels, height_in, width_in,
        kernel_size, stride, padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, 
                                   int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, 
                 stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, 
                                                  kernel_size, stride=stride, 
                                                  padding=padding, 
                                                  output_padding=output_padding,
                                                  groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x, self.conv_transpose2d.kernel_size[0], 
            self.conv_transpose2d.stride[0], 
            self.conv_transpose2d.padding[0], 
            self.conv_transpose2d.output_padding[0]
        )