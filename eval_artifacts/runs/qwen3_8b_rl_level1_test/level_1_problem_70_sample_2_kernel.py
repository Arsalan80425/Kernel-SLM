import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    int n = idx / (out_channels * output_depth * output_height * output_width);
    int c_out = (idx / (output_depth * output_height * output_width)) % out_channels;
    int d_out = (idx / (output_height * output_width)) % output_depth;
    int h_out = (idx / output_width) % output_height;
    int w_out = idx % output_width;

    int input_c = (c_out / groups) * groups + (c_out % groups) * in_channels / groups;
    int weight_c_in = (c_out % groups) * in_channels / groups;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_out * stride_d - kd * dilation_d - padding_d;
        if (d_in < 0 || d_in >= input_depth) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_out * stride_h - kh * dilation_h - padding_h;
            if (h_in < 0 || h_in >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_out * stride_w - kw * dilation_w - padding_w;
                if (w_in < 0 || w_in >= input_width) continue;

                int input_idx = n * in_channels * input_depth * input_height * input_width +
                                input_c * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h_in * input_width +
                                w_in;
                int weight_idx = (weight_c_in) * out_channels * kernel_d * kernel_h * kernel_w +
                                 c_out * kernel_d * kernel_h * kernel_w +
                                 kd * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;
                
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    int out_channels = weight.size(0);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);
    
    int output_depth = (input_depth + 2 * padding_d - output_padding_d) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - output_padding_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());
    
    int total_elements = batch_size * out_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        dilation_d, dilation_h, dilation_w,
        groups
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_d, int stride_h, int stride_w, 
                                    int padding_d, int padding_h, int padding_w, int output_padding_d, int output_padding_h, 
                                    int output_padding_w, int dilation_d, int dilation_h, int dilation_w, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, 
                                                stride=stride, padding=padding, output_padding=output_padding, 
                                                dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stride_d = self.conv_transpose3d.stride[0]
        stride_h = self.conv_transpose3d.stride[1]
        stride_w = self.conv_transpose3d.stride[2]
        padding_d = self.conv_transpose3d.padding[0]
        padding_h = self.conv_transpose3d.padding[1]
        padding_w = self.conv_transpose3d.padding[2]
        output_padding_d = self.conv_transpose3d.output_padding[0]
        output_padding_h = self.conv_transpose3d.output_padding[1]
        output_padding_w = self.conv_transpose3d.output_padding[2]
        dilation_d = self.conv_transpose3d.dilation[0]
        dilation_h = self.conv_transpose3d.dilation[1]
        dilation_w = self.conv_transpose3d.dilation[2]
        groups = self.conv_transpose3d.groups
        
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x, self.conv_transpose3d.weight, stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w, output_padding_d, output_padding_h,
            output_padding_w, dilation_d, dilation_h, dilation_w, groups
        )