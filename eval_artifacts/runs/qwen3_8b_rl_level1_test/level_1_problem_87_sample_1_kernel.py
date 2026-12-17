import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for pointwise convolution
source = """
#include <torch/extension.h>

__global__ void pointwise_conv_kernel(const float* input, const float* weight, float* output, 
                                     int num_elements, bool has_bias, float* bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int n = idx / (out_channels * height * width);
        int remainder = idx % (out_channels * height * width);
        int c_out = remainder / (height * width);
        remainder %= (height * width);
        int h = remainder / width;
        int w = remainder % width;
        
        int c_in = c_out;
        int input_idx = n * in_channels * height * width + c_in * height * width + h * width + w;
        float val = input[input_idx] * weight[c_in * out_channels + c_out];
        
        if (has_bias) {
            val += bias[c_out];
        }
        output[idx] = val;
    }
}

torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight, bool has_bias, torch::Tensor bias) {
    int num_elements = input.numel();
    auto output = torch::empty_like(input);
    
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    pointwise_conv_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        num_elements,
        has_bias,
        bias.const_data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight, bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
pointwise_conv = load_inline(
    name='pointwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['pointwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pointwise_conv.pointwise_conv_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.bias is not None,
            self.conv1d.bias
        )