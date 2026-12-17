import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output, 
                              int kernel_h, int kernel_w, int stride_h, int stride_w, 
                              int padding_h, int padding_w, int dilation_h, int dilation_w,
                              int groups, int channels, int kernel_channels, int input_h, int input_w,
                              int output_h, int output_w) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_h * output_w * channels) return;

    int n = index / (output_h * output_w);
    int remaining = index % (output_h * output_w);
    int oh = remaining / output_w;
    int ow = remaining % output_w;

    int input_start_h = oh * stride_h - padding_h;
    int input_start_w = ow * stride_w - padding_w;

    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h_idx = input_start_h + kh * dilation_h;
            if (input_h_idx < 0 || input_h_idx >= input_h) continue;
            
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w_idx = input_start_w + kw * dilation_w;
                if (input_w_idx < 0 || input_w_idx >= input_w) continue;
                
                int input_c = g * kernel_channels + (kh * kernel_w + kw);
                int input_idx = n * channels * input_h * input_w + input_c * input_h * input_w + input_h_idx * input_w + input_w_idx;
                int weight_idx = g * kernel_channels * kernel_h * kernel_w + (kh * kernel_w + kw) * kernel_channels + input_c;
                
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[index] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_h, int kernel_w, 
                          int stride_h, int stride_w, int padding_h, int padding_w, 
                          int dilation_h, int dilation_w, int groups) {
    int channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;
    
    torch::Tensor output = torch::empty({input.size(0), channels, output_h, output_w}, input.options());
    
    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        channels,
        kernel_h * kernel_w * groups,
        input_h, input_w,
        output_h, output_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_h, int kernel_w, 
                          int stride_h, int stride_w, int padding_h, int padding_w, 
                          int dilation_h, int dilation_w, int groups);
"""

# Load the CUDA extension
conv2d_cuda = load_inline(
    name='conv2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv2d.kernel_size
        stride_h, stride_w = self.conv2d.stride
        padding_h, padding_w = self.conv2d.padding
        dilation_h, dilation_w = self.conv2d.dilation
        groups = self.conv2d.groups
        
        return conv2d_cuda.conv2d_cuda(x, self.conv2d.weight, kernel_h, kernel_w,
                                        stride_h, stride_w, padding_h, padding_w,
                                        dilation_h, dilation_w, groups)