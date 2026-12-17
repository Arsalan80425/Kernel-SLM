import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for transposed 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int dilation_depth, int dilation_height, int dilation_width,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Decompose index into output dimensions
    int d_out = output_depth;
    int h_out = output_height;
    int w_out = output_width;
    int c_out = out_channels;
    int b_out = batch_size;

    int out_idx = idx;
    int c_out_idx = out_idx % c_out;
    out_idx /= c_out;
    int d_out_idx = out_idx % d_out;
    out_idx /= d_out;
    int h_out_idx = out_idx % h_out;
    out_idx /= h_out;
    int b_out_idx = out_idx;

    int c_in_idx = c_out_idx / groups;
    int input_depth_start = d_out_idx * stride_depth - padding_depth;
    int input_height_start = h_out_idx * stride_height - padding_height;
    int input_width_start = w_out_idx * stride_width - padding_width;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_depth; ++kd) {
        int input_d = input_depth_start + kd * dilation_depth;
        if (input_d < 0 || input_d >= input_depth) continue;

        for (int kh = 0; kh < kernel_height; ++kh) {
            int input_h = input_height_start + kh * dilation_height;
            if (input_h < 0 || input_h >= input_height) continue;

            for (int kw = 0; kw < kernel_width; ++kw) {
                int input_w = input_width_start + kw * dilation_width;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_idx = b_out_idx * in_channels * input_depth * input_height * input_width +
                                c_in_idx * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;

                int weight_idx = c_out_idx * in_channels * kernel_depth * kernel_height * kernel_width +
                                 c_in_idx * kernel_depth * kernel_height * kernel_width +
                                 kd * kernel_height * kernel_width +
                                 kh * kernel_width +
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
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int dilation_depth, int dilation_height, int dilation_width,
    int groups
) {
    // Calculate output dimensions
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int output_depth = (input_depth + 2 * padding_depth - output_padding_depth) / stride_depth + 1;
    int output_height = (input_height + 2 * padding_height - output_padding_height) / stride_height + 1;
    int output_width = (input_width + 2 * padding_width - output_padding_width) / stride_width + 1;

    auto output = torch::empty({input.size(0), weight.size(0), output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        input.size(1),
        weight.size(0),
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        output_padding_depth, output_padding_height, output_padding_width,
        dilation_depth, dilation_height, dilation_width,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int dilation_depth, int dilation_height, int dilation_width,
    int groups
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                                                stride=stride, padding=padding, output_padding=output_padding, 
                                                dilation=dilation, groups=groups, bias=bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.kernel_size[0], self.conv_transpose3d.kernel_size[1], self.conv_transpose3d.kernel_size[2],
            self.conv_transpose3d.stride[0], self.conv_transpose3d.stride[1], self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0], self.conv_transpose3d.padding[1], self.conv_transpose3d.padding[2],
            self.conv_transpose3d.output_padding[0], self.conv_transpose3d.output_padding[1], self.conv_transpose3d.output_padding[2],
            self.conv_transpose3d.dilation[0], self.conv_transpose3d.dilation[1], self.conv_transpose3d.dilation[2],
            self.conv_transpose3d.groups
        )