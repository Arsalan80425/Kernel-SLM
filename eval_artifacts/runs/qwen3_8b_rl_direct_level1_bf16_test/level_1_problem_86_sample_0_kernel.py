import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused depthwise and pointwise convolution CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_pointwise_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int input_h,
    int input_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_h * output_w) return;

    // Calculate output indices
    int b = idx / (out_channels * output_h * output_w);
    int remaining = idx % (out_channels * output_h * output_w);
    int c_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    // Calculate input window for depthwise convolution
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;
    int h_end = h_start + kernel_size * dilation;
    int w_end = w_start + kernel_size * dilation;

    // Apply depthwise convolution
    float sum = 0.0f;
    for (int i = h_start; i < h_end; i += dilation) {
        for (int j = w_start; j < w_end; j += dilation) {
            int h_in = i;
            int w_in = j;
            if (h_in >= 0 && h_in < input_h && w_in >= 0 && w_in < input_w) {
                int c_in = h_in * input_w + w_in;
                sum += input[b * in_channels * input_h * input_w + c_in * input_h * input_w + h_in * input_w + w_in] *
                       depthwise_weights[c_in * kernel_size * kernel_size + (i - h_start) * dilation * input_w + (j - w_start) * dilation];
            }
        }
    }

    // Apply pointwise convolution
    output[idx] = sum * pointwise_weights[c_out * in_channels + c_in];
}

torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_size = depthwise_weights.size(2);
    int output_h = (input_h + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_w = (input_w + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int out_channels = pointwise_weights.size(0);

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_pointwise_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        depthwise_weights.contiguous().data_ptr<float>(),
        pointwise_weights.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        input_h,
        input_w,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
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
    functions=['fused_depthwise_pointwise_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_depthwise_pointwise_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight,
            self.depthwise.stride[0],
            self.depthwise.padding[0],
            self.depthwise.dilation[0]
        )