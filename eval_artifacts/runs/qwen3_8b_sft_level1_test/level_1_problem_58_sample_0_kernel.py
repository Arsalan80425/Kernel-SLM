import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int output_channels,
    int output_depth,
    int output_height,
    int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_pad_d, int output_pad_h, int output_pad_w,
    bool has_bias,
    const float* bias,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_channels * output_depth * output_height * output_width) return;

    int c_out = idx / (output_depth * output_height * output_width);
    int remaining = idx % (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    int c_in = c_out * input_channels / output_channels;
    int d_in_start = d_out * stride_d - pad_d;
    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;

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

                int input_idx = c_in * input_depth * input_height * input_width + 
                                d_in * input_height * input_width + 
                                h_in * input_width + 
                                w_in;
                int weight_idx = c_in * kernel_d * kernel_h * kernel_w * output_channels / groups + 
                                 kd * kernel_h * kernel_w * output_channels / groups + 
                                 kh * kernel_w * output_channels / groups + 
                                 kw * output_channels / groups + c_out;
                
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    if (has_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_pad_d, int output_pad_h, int output_pad_w
) {
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    int output_channels = weight.size(0);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);
    
    int output_depth = (input_depth + 2 * pad_d - kernel_d) / stride_d + output_pad_d + 1;
    int output_height = (input_height + 2 * pad_h - kernel_h) / stride_h + output_pad_h + 1;
    int output_width = (input_width + 2 * pad_w - kernel_w) / stride_w + output_pad_w + 1;
    
    auto output = torch::empty({input.size(0), output_channels, output_depth, output_height, output_width}, input.options());
    
    bool has_bias = bias.defined();
    
    int total_elements = output_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_channels,
        output_depth,
        output_height,
        output_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        output_pad_d, output_pad_h, output_pad_w,
        has_bias,
        bias.const_data_ptr<float>() if has_bias else nullptr,
        1
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w, int pad_d, int pad_h, int pad_w, int output_pad_d, int output_pad_h, int output_pad_w);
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
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([]),
            self.conv_transpose3d.stride[0], self.conv_transpose3d.stride[1], self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0], self.conv_transpose3d.padding[1], self.conv_transpose3d.padding[2],
            self.conv_transpose3d.output_padding[0], self.conv_transpose3d.output_padding[1], self.conv_transpose3d.output_padding[2]
        )