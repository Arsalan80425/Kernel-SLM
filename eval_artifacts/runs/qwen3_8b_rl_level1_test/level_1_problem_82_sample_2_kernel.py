import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution and bias
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_bias_kernel(const float* input, const float* weight, float* output, int M, int C, int H_in, int W_in, int kernel_size, int stride, int padding, const float* bias, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * H_out * W_out);
    int rem = idx % (C * H_out * W_out);
    int c = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window start positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for(int i = 0; i < kernel_size; ++i) {
        for(int j = 0; j < kernel_size; ++j) {
            int h_in = h_start + i;
            int w_in = w_start + j;
            if(h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                sum += input[n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in] * weight[i * kernel_size + j];
            }
        }
    }
    sum += bias[c];
    output[idx] = sum;
}

torch::Tensor fused_conv2d_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding) {
    int M = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_size = weight.size(2);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({M, C, H_out, W_out}, input.options());
    
    int total_elements = M * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv2d_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        M, C, H_in, W_in,
        kernel_size, stride, padding,
        bias.data_ptr<float>(),
        H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_conv2d_bias_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.stride[0],
            self.conv2d.padding[0]
        )