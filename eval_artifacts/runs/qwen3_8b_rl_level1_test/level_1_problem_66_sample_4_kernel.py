import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int input_depth, int input_height, int input_width,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * input_depth * input_height * input_width) return;

    // Calculate output indices
    int n = idx / (out_channels * input_depth * input_height * input_width);
    int remaining = idx % (out_channels * input_depth * input_height * input_width);
    int c = remaining / (input_depth * input_height * input_width);
    int d = (remaining / (input_height * input_width)) % input_depth;
    int h = (remaining / input_width) % input_height;
    int w = remaining % input_width;

    // Calculate input window start positions
    int start_d = d * stride_d - padding_d;
    int start_h = h * stride_h - padding_h;
    int start_w = w * stride_w - padding_w;

    float sum = 0.0f;
    
    // Iterate over kernel window
    for (int kd = 0; kd < kernel_depth; ++kd) {
        int id = start_d + kd * dilation_d;
        if (id < 0 || id >= input_depth) continue;
        
        for (int kh = 0; kh < kernel_height; ++kh) {
            int ih = start_h + kh * dilation_h;
            if (ih < 0 || ih >= input_height) continue;
            
            for (int kw = 0; kw < kernel_width; ++kw) {
                int iw = start_w + kw * dilation_w;
                if (iw < 0 || iw >= input_width) continue;

                // Calculate input channel index
                int in_c = (c / groups) * in_channels / groups + (threadIdx.x / 32) % in_channels;
                if (in_c >= in_channels) continue;

                // Calculate weight index
                int weight_idx = (n * out_channels + c) * groups * kernel_depth * kernel_height * kernel_width +
                                 (in_c / groups) * groups * kernel_depth * kernel_height * kernel_width +
                                 kd * kernel_height * kernel_width + kh * kernel_width + kw;
                
                sum += input[(n * in_channels + in_c) * input_depth * input_height * input_width +
                             id * input_height * input_width + 
                             ih * input_width + 
                             iw] * weight[weight_idx];
            }
        }
    }

    // Apply bias if present
    if (bias) {
        int bias_idx = (n * out_channels + c) * groups;
        sum += bias[bias_idx];
    }

    output[idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups
) {
    // Get tensor dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    int out_channels = weight.size(0);
    int kernel_depth = weight.size(2);
    int kernel_height = weight.size(3);
    int kernel_width = weight.size(4);
    
    // Calculate output dimensions
    int output_depth = (input_depth + 2 * padding_d - dilation_d * (kernel_depth - 1)) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - dilation_h * (kernel_height - 1)) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - dilation_w * (kernel_width - 1)) / stride_w + 1;
    
    // Create output tensor
    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());
    
    // Launch kernel
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_depth, input_height, input_width,
        kernel_depth, kernel_height, kernel_width,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        groups
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups
);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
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
        return conv3d_cuda.conv3d_cuda(
            x, self.conv3d.weight, self.conv3d.bias,
            self.conv3d.stride[0], self.conv3d.stride[1], self.conv3d.stride[2],
            self.conv3d.padding[0], self.conv3d.padding[1], self.conv3d.padding[2],
            self.conv3d.dilation[0], self.conv3d.dilation[1], self.conv3d.dilation[2],
            self.conv3d.groups
        )