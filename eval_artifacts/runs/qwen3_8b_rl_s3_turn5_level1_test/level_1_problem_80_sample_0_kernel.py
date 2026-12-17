import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d and Tanh
source = """
#include <torch/extension.h>

__global__ void conv_tanh_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int H_out, int W_out,
    int input_channels, int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int output_channels, int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * H_out * W_out) return;

    int b = idx / (output_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % output_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = start_h + kh * dilation_h;
        if (h_in < 0 || h_in >= input_channels) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = start_w + kw * dilation_w;
            if (w_in < 0 || w_in >= input_channels) continue;

            int input_idx = b * input_channels * kernel_h * kernel_w + c_out * kernel_h * kernel_w + kh * kernel_w + kw;
            sum += input[input_idx] * weight[h_in * kernel_w + w_in];
        }
    }

    sum += bias[c_out] if bias else 0.0f;
    output[idx] = tanhf(sum);
}

torch::Tensor conv_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w
) {
    int B = input.size(0);
    int input_C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({B, weight.size(0), H_out, W_out}, input.options());

    int total_elements = B * weight.size(0) * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        H_out, W_out,
        input_C, kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        weight.size(0), B
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w
);
"""

# Load the CUDA extension
conv_tanh_extension = load_inline(
    name='conv_tanh_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv2d.kernel_size
        stride_h, stride_w = self.conv2d.stride
        padding_h, padding_w = self.conv2d.padding
        dilation_h, dilation_w = self.conv2d.dilation

        return conv_tanh_extension.conv_tanh_cuda(
            x, self.conv2d.weight, self.conv2d.bias,
            kernel_h, kernel_w,
            stride_h, stride_w,
            padding_h, padding_w,
            dilation_h, dilation_w
        )