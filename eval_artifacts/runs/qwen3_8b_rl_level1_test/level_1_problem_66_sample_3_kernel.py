import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(const float* input, const float* weight, float* output,
                              int input_channels, int input_depth, int input_height, int input_width,
                              int kernel_d, int kernel_h, int kernel_w,
                              int stride_d, int stride_h, int stride_w,
                              int padding_d, int padding_h, int padding_w,
                              int output_depth, int output_height, int output_width,
                              int groups, int channels_per_group) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_depth * output_height * output_width * groups) return;

    int n = idx / (output_depth * output_height * output_width * groups);
    int remainder = idx % (output_depth * output_height * output_width * groups);
    int d = remainder / (output_height * output_width * groups);
    remainder = remainder % (output_height * output_width * groups);
    int h = remainder / (output_width * groups);
    remainder = remainder % (output_width * groups);
    int w = remainder / groups;
    int g = remainder % groups;

    int input_d_start = d * stride_d - padding_d;
    int input_h_start = h * stride_h - padding_h;
    int input_w_start = w * stride_w - padding_w;

    float sum = 0.0f;

    for (int c = 0; c < channels_per_group; ++c) {
        for (int kd = 0; kd < kernel_d; ++kd) {
            for (int kh = 0; kh < kernel_h; ++kh) {
                for (int kw = 0; kw < kernel_w; ++kw) {
                    int input_d = input_d_start + kd;
                    int input_h = input_h_start + kh;
                    int input_w = input_w_start + kw;

                    if (input_d >= 0 && input_d < input_depth &&
                        input_h >= 0 && input_h < input_height &&
                        input_w >= 0 && input_w < input_width) {
                        
                        int input_idx = n * input_channels * input_depth * input_height * input_width +
                                        (g * input_channels + c) * input_depth * input_height * input_width +
                                        input_d * input_height * input_width +
                                        input_h * input_width +
                                        input_w;
                        
                        int weight_idx = g * channels_per_group * kernel_d * kernel_h * kernel_w +
                                         c * kernel_d * kernel_h * kernel_w +
                                         kd * kernel_h * kernel_w +
                                         kh * kernel_w +
                                         kw;

                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride,
                           std::vector<int64_t> padding, std::vector<int64_t> kernel_size) {
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];
    
    int stride_d = stride[0];
    int stride_h = stride[1];
    int stride_w = stride[2];
    
    int padding_d = padding[0];
    int padding_h = padding[1];
    int padding_w = padding[2];
    
    int output_depth = (input_depth + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w) / stride_w + 1;
    
    int groups = input_channels / weight.size(1);
    int channels_per_group = input_channels / groups;

    auto output = torch::empty({input.size(0), weight.size(0), output_depth, output_height, output_width}, input.options());

    int total_output_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_output_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        input_depth,
        input_height,
        input_width,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        output_depth,
        output_height,
        output_width,
        groups,
        channels_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride,
                           std::vector<int64_t> padding, std::vector<int64_t> kernel_size);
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
            self.conv3d.stride,
            self.conv3d.padding,
            self.conv3d.kernel_size
        )