import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused depthwise convolution with bias
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(
    const float* input, const float* weight, float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int C_out, int H_out, int W_out,
    bool has_bias, const float* bias) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window parameters
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    
    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * H * W + c * H * W + h_in_start * W + w_in_start;
        if (input_idx >= n*C*H*W || input_idx >= n*C*H*W + C*H*W) continue;
        
        int weight_idx = c * C_out + c_out;
        if (weight_idx >= C * C_out) continue;
        
        float val = input[input_idx] * weight[weight_idx];
        if (has_bias) val += bias[c_out];
        sum += val;
    }

    output[idx] = sum;
}

torch::Tensor fused_conv2d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride, int padding) {

    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int kernel_size = weight.size(0);

    auto output = torch::empty({N, C, H, W}, input.options());

    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        C, H, W,
        bias.defined(), bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_conv2d_cuda(
            x, 
            self.conv2d.weight, 
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([], device=x.device, dtype=x.dtype), 
            self.conv2d.stride[0], 
            self.conv2d.padding[0]
        )