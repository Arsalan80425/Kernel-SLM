import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused depthwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_conv_kernel(
    const float* input,
    float* output,
    int input_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    float* weight,
    float* bias,
    int H_out,
    int W_out,
    int N,
    int C,
    int H_in,
    int W_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int ch = 0; ch < input_channels; ++ch) {
        int h_in_end = h_in_start + kernel_size;
        int w_in_end = w_in_start + kernel_size;
        
        for (int h = h_in_start; h < h_in_end; ++h) {
            for (int w = w_in_start; w < w_in_end; ++w) {
                if (h >= 0 && h < H_in && w >= 0 && w < W_in) {
                    sum += input[((n * C + ch) * H_in + h) * W_in + w];
                }
            }
        }
    }

    sum *= weight[c];
    if (bias) sum += bias[c];
    output[idx] = sum;
}

torch::Tensor fused_depthwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    auto input_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({input.size(0), input_channels, H_out, W_out}, input.options());
    
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        H_out,
        W_out,
        input.size(0),
        input_channels,
        H_in,
        W_in
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=(kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_depthwise_conv_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )