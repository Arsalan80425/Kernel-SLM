import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for pointwise conv2d
source = """
#include <torch/extension.h>

__global__ void pointwise_conv_kernel(const float* input, const float* weight, float* output, 
                                     int N, int C, int H, int W, 
                                     int M, int K, 
                                     bool has_bias, const float* bias) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * M * H * W;
    
    if (index >= total_elements) return;
    
    // Calculate output indices
    const int n = index / (M * H * W);
    const int mhw = index % (M * H * W);
    const int m = mhw / (H * W);
    const int hw = mhw % (H * W);
    const int h = hw / W;
    const int w = hw % W;
    
    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        const int weight_idx = m * C * K + c;
        sum += input[n * C * H * W + c * H * W + h * W + w] * weight[weight_idx];
    }
    
    if (has_bias) {
        sum += bias[m];
    }
    
    output[n * M * H * W + m * H * W + h * W + w] = sum;
}

torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight, 
                                 bool has_bias, torch::Tensor bias) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int M = weight.size(0);
    
    auto output = torch::empty({N, M, H, W}, input.options());
    const int num_elements = N * M * H * W;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    
    pointwise_conv_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        M, K,
        has_bias,
        bias.const_data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight, 
                                 bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
pointwise_conv = load_inline(
    name='pointwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['pointwise_conv_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pointwise_conv.pointwise_conv_cuda(
            x, 
            self.conv1d.weight, 
            self.conv1d.bias is not None, 
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0)
        )