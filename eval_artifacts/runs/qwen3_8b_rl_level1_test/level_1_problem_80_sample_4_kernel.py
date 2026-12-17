import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void convtranspose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    bool use_bias,
    float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * input_h * input_w) return;

    // Calculate output indices
    int n = idx / (out_channels * input_h * input_w);
    int remaining = idx % (out_channels * input_h * input_w);
    int c_out = remaining / (input_h * input_w);
    remaining = remaining % (input_h * input_w);
    int h_out = remaining / input_w;
    int w_out = remaining % input_w;

    // Calculate input start positions with padding
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Apply dilation
    h_start += (h_out - 1) * dilation_h;
    w_start += (w_out - 1) * dilation_w;

    // Calculate sum
    float sum = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        int h_in = h_start + i * dilation_h;
        if (h_in < 0 || h_in >= input_h) continue;
        for (int j = 0; j < kernel_w; ++j) {
            int w_in = w_start + j * dilation_w;
            if (w_in < 0 || w_in >= input_w) continue;
            int input_idx = n * in_channels * input_h * input_w + c_out * input_h * input_w + h_in * input_w + w_in;
            sum += input[input_idx] * weight[c_out * in_channels * kernel_h * kernel_w + i * kernel_w + j];
        }
    }

    // Add bias if needed
    if (use_bias) sum += bias[c_out];

    output[idx] = sum;
}

torch::Tensor convtranspose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_channels = weight.size(0);
    int output_h = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    convtranspose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        bias.defined(),
        bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor convtranspose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
);
"""

# Load CUDA extension
convtranspose2d = load_inline(
    name='convtranspose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['convtranspose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return convtranspose2d.convtranspose2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1]
        )