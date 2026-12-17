import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused conv2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                    int batch_size, int in_channels, int H_in, int W_in, int kernel_size, 
                                    int H_out, int W_out, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * in_channels * H_out * W_out) return;

    int n = idx / (in_channels * H_out * W_out);
    int remaining = idx % (in_channels * H_out * W_out);
    int c = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int start_h = h_out * stride - padding;
    int end_h = start_h + kernel_size;

    float sum = 0.0f;
    for (int kh = start_h; kh < end_h && kh < H_in; ++kh) {
        int input_h = kh + dilation;
        sum += input[input_h * W_in * in_channels + c * W_in + w_out];
    }

    sum += bias[c];
    output[idx] = sum * weight[c];
}

torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                int kernel_size, int stride, int padding, int dilation) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, in_channels, H_out, W_out}, input.options());
    int num_elements = output.numel();

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, H_in, W_in, kernel_size, H_out, W_out,
        stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
fused_conv2d = load_inline(
    name='fused_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=(kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv2d.weight
        bias = self.conv2d.bias
        kernel_size = self.conv2d.kernel_size[0]
        stride = self.conv2d.stride[0]
        padding = self.conv2d.padding[0]
        dilation = self.conv2d.dilation[0]
        return fused_conv2d.fused_conv2d_cuda(x, weight, bias, kernel_size, stride, padding, dilation)