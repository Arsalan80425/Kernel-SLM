import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ConvTranspose2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch_size,
    int input_channels,
    int input_height,
    int input_width,
    int output_channels,
    int output_height,
    int output_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_height * output_width) return;

    // Calculate output indices
    int n = idx / (output_channels * output_height * output_width);
    int remaining = idx % (output_channels * output_height * output_width);
    int c_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input window
    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;
    int h_in_end = h_in_start + kernel_h;
    int w_in_end = w_in_start + kernel_w;

    // Clamp window within input bounds
    h_in_start = max(h_in_start, 0);
    w_in_start = max(w_in_start, 0);
    h_in_end = min(h_in_end, input_height);
    w_in_end = min(w_in_end, input_width);

    float sum = 0.0f;
    for (int h_in = h_in_start; h_in < h_in_end; h_in += dilation_h) {
        for (int w_in = w_in_start; w_in < w_in_end; w_in += dilation_w) {
            int input_idx = n * input_channels * input_height * input_width +
                           c_out * input_height * input_width +
                           h_in * input_width +
                           w_in;
            sum += input[input_idx] * weight[c_out * input_channels * kernel_h * kernel_w +
                                             h_in - h_in_start * dilation_h * input_channels +
                                             w_in - w_in_start * dilation_w];
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    
    int output_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    
    int output_height = (input_height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_width = (input_width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    auto output = torch::empty({batch_size, output_channels, output_height, output_width}, input.options());
    
    int total_elements = batch_size * output_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_channels,
        input_height,
        input_width,
        output_channels,
        output_height,
        output_width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2)

    def forward(self, x):
        # Extract parameters from self.conv1
        weight = self.conv1.weight
        stride_h = self.conv1.stride[0]
        stride_w = self.conv1.stride[1]
        pad_h = self.conv1.padding[0]
        pad_w = self.conv1.padding[1]
        dilation_h = self.conv1.dilation[0]
        dilation_w = self.conv1.dilation[1]
        
        # Get input tensor
        input = x
        
        # Execute fused CUDA kernel
        return conv_transpose2d.conv_transpose2d_cuda(
            input,
            weight,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w
        )