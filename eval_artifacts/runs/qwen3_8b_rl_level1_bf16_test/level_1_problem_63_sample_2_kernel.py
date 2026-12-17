import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d with optional bias
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int H_in, int W_in,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    int b = idx / (out_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % out_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in_start = h_out * stride - kh * dilation;
        if (h_in_start < padding) h_in_start = 0;
        if (h_in_start + kernel_size * dilation > H_in) h_in_start = H_in - kernel_size * dilation;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in_start = w_out * stride - kw * dilation;
            if (w_in_start < padding) w_in_start = 0;
            if (w_in_start + kernel_size * dilation > W_in) w_in_start = W_in - kernel_size * dilation;

            int h_in = h_in_start + kh * dilation;
            int w_in = w_in_start + kw * dilation;

            for (int c_in = 0; c_in < in_channels; ++c_in) {
                int input_idx = b * in_channels * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                float input_val = input[input_idx];

                int weight_idx = c_in * out_channels * kernel_size * kernel_size + c_out * kernel_size * kernel_size + kh * kernel_size + kw;
                float weight_val = weight[weight_idx];

                sum += input_val * weight_val;
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    output[idx] = sum;
}

torch::Tensor fused_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);

    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = batch_size * out_channels * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        H_in, W_in,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
"""

# Load the CUDA extension
fused_conv_cuda = load_inline(
    name='fused_conv_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv_cuda.fused_conv_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )