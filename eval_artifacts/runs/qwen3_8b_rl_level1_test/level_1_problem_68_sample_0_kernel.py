import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for transposed 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input, float* output,
    int in_channels, int out_channels,
    int kernel_depth, int kernel_width, int kernel_height,
    int stride_depth, int stride_width, int stride_height,
    int padding_depth, int padding_width, int padding_height,
    int output_padding_depth, int output_padding_width, int output_padding_height,
    int groups, bool has_bias, const float* bias,
    int batch_size, int input_depth, int input_width, int input_height,
    int output_depth, int output_width, int output_height
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_width * output_height) return;

    // Calculate output indices
    int n = idx / (out_channels * output_depth * output_width * output_height);
    int remainder = idx % (out_channels * output_depth * output_width * output_height);
    int c_out = remainder / (output_depth * output_width * output_height);
    remainder %= (output_depth * output_width * output_height);
    int d_out = remainder / (output_width * output_height);
    remainder %= (output_width * output_height);
    int w_out = remainder / output_height;
    int h_out = remainder % output_height;

    // Calculate input indices
    int c_in = c_out * in_channels / out_channels;
    int d_start = d_out * stride_depth - padding_depth;
    int w_start = w_out * stride_width - padding_width;
    int h_start = h_out * stride_height - padding_height;

    // Check boundaries
    if (d_start < 0 || d_start >= input_depth || w_start < 0 || w_start >= input_width || h_start < 0 || h_start >= input_height) {
        output[idx] = 0.0f;
        return;
    }

    // Calculate sum
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_depth; ++kd) {
        int d_in = d_start + kd;
        if (d_in < 0 || d_in >= input_depth) continue;
        
        for (int kw = 0; kw < kernel_width; ++kw) {
            int w_in = w_start + kw;
            if (w_in < 0 || w_in >= input_width) continue;
            
            for (int kh = 0; kh < kernel_height; ++kh) {
                int h_in = h_start + kh;
                if (h_in < 0 || h_in >= input_height) continue;
                
                int input_idx = n * in_channels * input_depth * input_width * input_height +
                               c_in * input_depth * input_width * input_height +
                               d_in * input_width * input_height +
                               w_in * input_height +
                               h_in;
                sum += input[input_idx];
            }
        }
    }

    // Apply bias if present
    if (has_bias) sum += bias[c_out];

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, 
    int out_channels, 
    int kernel_depth, int kernel_width, int kernel_height,
    int stride_depth, int stride_width, int stride_height,
    int padding_depth, int padding_width, int padding_height,
    int output_padding_depth, int output_padding_width, int output_padding_height,
    int groups, bool has_bias, torch::Tensor bias
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(input.size(1) % groups == 0, "Input channels must be divisible by groups");
    TORCH_CHECK(out_channels % groups == 0, "Output channels must be divisible by groups");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);

    // Calculate output dimensions
    int output_depth = (input_depth - 1) * stride_depth + kernel_depth - 2 * padding_depth + output_padding_depth;
    int output_width = (input_width - 1) * stride_width + kernel_width - 2 * padding_width + output_padding_width;
    int output_height = (input_height - 1) * stride_height + kernel_height - 2 * padding_height + output_padding_height;

    torch::Tensor output = torch::empty({batch_size, out_channels, output_depth, output_width, output_height}, input.options());

    int total_elements = batch_size * out_channels * output_depth * output_width * output_height;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels, out_channels,
        kernel_depth, kernel_width, kernel_height,
        stride_depth, stride_width, stride_height,
        padding_depth, padding_width, padding_height,
        output_padding_depth, output_padding_width, output_padding_height,
        groups, has_bias,
        bias.const_data_ptr<float>() if has_bias else nullptr,
        batch_size, in_channels, input_depth, input_width, input_height,
        output_depth, output_width, output_height
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, 
    int out_channels, 
    int kernel_depth, int kernel_width, int kernel_height,
    int stride_depth, int stride_width, int stride_height,
    int padding_depth, int padding_width, int padding_height,
    int output_padding_depth, int output_padding_width, int output_padding_height,
    int groups, bool has_bias, torch::Tensor bias
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv_transpose3d.kernel_size
        stride = self.conv_transpose3d.stride
        padding = self.conv_transpose3d.padding
        output_padding = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups
        has_bias = self.conv_transpose3d.bias is not None
        
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.out_channels,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2],
            groups,
            has_bias,
            self.conv_transpose3d.bias if has_bias else torch.tensor([], dtype=x.dtype)
        )