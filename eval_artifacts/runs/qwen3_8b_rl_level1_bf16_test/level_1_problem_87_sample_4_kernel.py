import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for pointwise 2D convolution
source = """
#include <torch/extension.h>

__global__ void pointwise_conv_kernel(
    const float* input,
    const float* weight,
    float* output,
    int num_elements,
    int in_channels,
    int out_channels,
    bool has_bias,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate the input dimensions
    int batch = idx / (in_channels * height * width);
    int remaining = idx % (in_channels * height * width);
    int channel = remaining / (height * width);
    int spatial = remaining % (height * width);
    int h = spatial / width;
    int w = spatial % width;

    // Calculate the output channel index
    int out_c = channel % out_channels;

    // Compute the result
    float val = input[idx];
    float result = val * weight[out_c * in_channels + channel];
    
    if (has_bias) {
        result += bias[out_c];
    }
    
    output[idx] = result;
}

torch::Tensor pointwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    bool has_bias,
    torch::Tensor bias
) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    pointwise_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        in_channels,
        out_channels,
        has_bias,
        bias.data_ptr<float>()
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