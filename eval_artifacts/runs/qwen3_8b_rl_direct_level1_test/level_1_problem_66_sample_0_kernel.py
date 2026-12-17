import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int b = idx / (out_channels * output_depth * output_height * output_width);
    int remaining = idx % (out_channels * output_depth * output_height * output_width);
    int c_out = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input window start indices
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Apply dilation
    d_start += (dilation_d - 1) * (d_out * stride_d - padding_d) / stride_d;
    h_start += (dilation_h - 1) * (h_out * stride_h - padding_h) / stride_h;
    w_start += (dilation_w - 1) * (w_out * stride_w - padding_w) / stride_w;

    // Check if window is within bounds
    if (d_start < 0 || d_start + kernel_d > input_depth || 
        h_start < 0 || h_start + kernel_h > input_height || 
        w_start < 0 || w_start + kernel_w > input_width) {
        output[idx] = 0.0f;
        return;
    }

    // Calculate sum of products
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in = d_start + kd * dilation_d;
                int h_in = h_start + kh * dilation_h;
                int w_in = w_start + kw * dilation_w;

                int input_idx = b * in_channels * input_depth * input_height * input_width +
                                c_in * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h_in * input_width +
                                w_in;

                int weight_idx = c_out * in_channels / groups * kernel_d * kernel_h * kernel_w +
                                 c_in * kernel_d * kernel_h * kernel_w +
                                 kd * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];
    int stride_d = stride[0];
    int stride_h = stride[1];
    int stride_w = stride[2];
    int padding_d = padding[0];
    int padding_h = padding[1];
    int padding_w = padding[2];
    int dilation_d = dilation[0];
    int dilation_h = dilation[1];
    int dilation_w = dilation[2];

    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * out_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
"""

# Load the CUDA extension
conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_extension.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([]),
            self.conv3d.kernel_size,
            self.conv3d.stride,
            self.conv3d.padding,
            self.conv3d.dilation,
            self.conv3d.groups
        )