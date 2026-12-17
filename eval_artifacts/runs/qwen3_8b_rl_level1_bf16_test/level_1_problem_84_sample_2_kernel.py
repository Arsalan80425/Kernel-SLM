import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for depthwise 2D convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int input_width,
    int input_height,
    int output_width,
    int output_height,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate 4D output indices
    int n = idx / (out_channels * output_width * output_height);
    int c = (idx / (output_width * output_height)) % out_channels;
    int h_out = (idx / output_width) % output_height;
    int w_out = idx % output_width;

    // Calculate input window indices
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Sum over input channels with weight
    float sum = 0.0f;
    for (int ch = 0; ch < in_channels; ++ch) {
        int h_in_end = h_in_start + kernel_size;
        int w_in_end = w_in_start + kernel_size;
        
        // Check window boundaries
        if (h_in_end > input_height || w_in_end > input_width) {
            break;
        }
        
        // Sum with weight
        sum += input[n * in_channels * input_height * input_width + 
                     ch * input_height * input_width + 
                     h_in_start * input_width + 
                     w_in_start] * weight[ch * kernel_size * kernel_size + 
                                          (h_out % kernel_size) * kernel_size + 
                                          (w_out % kernel_size)];
    }
    
    output[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(1);
    
    // Calculate output dimensions
    int input_width = input.size(3);
    int input_height = input.size(2);
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({input.size(0), out_channels, output_height, output_width}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        input_width,
        input_height,
        output_width,
        output_height,
        total_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
"""

# Load the CUDA extension
depthwise_conv2d = load_inline(
    name='depthwise_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv2d.depthwise_conv2d_cuda(x, self.conv2d.weight, self.conv2d.stride[0], self.conv2d.padding[0])