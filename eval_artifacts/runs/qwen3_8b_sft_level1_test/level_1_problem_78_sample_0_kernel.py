import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int H_out,
    int W_out,
    int input_H,
    int input_W,
    int kernel_H,
    int kernel_W,
    int stride_H,
    int stride_W,
    int padding_H,
    int padding_W,
    int dilation_H,
    int dilation_W,
    bool has_bias,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    int n = idx / (out_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % out_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;

    int input_h_start = h_out * stride_H - padding_H;
    int input_w_start = w_out * stride_W - padding_W;

    for (int kh = 0; kh < kernel_H; ++kh) {
        int input_h = input_h_start + kh * dilation_H;
        if (input_h < 0 || input_h >= input_H) continue;

        for (int kw = 0; kw < kernel_W; ++kw) {
            int input_w = input_w_start + kw * dilation_W;
            if (input_w < 0 || input_w >= input_W) continue;

            int input_c = (c_out * in_channels) / out_channels;
            sum += input[input_c * input_H * input_W + input_h * input_W + input_w];
        }
    }

    if (has_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_H,
    int stride_W,
    int padding_H,
    int padding_W
) {
    auto input_size = input.sizes();
    auto weight_size = weight.sizes();
    auto bias_size = bias.sizes();

    int batch_size = input_size[0];
    int in_channels = input_size[1];
    int input_H = input_size[2];
    int input_W = input_size[3];
    int kernel_H = weight_size[2];
    int kernel_W = weight_size[3];
    int out_channels = weight_size[0];
    int H_out = (input_H + 2 * padding_H - dilation_H * (kernel_H - 1) - 1) / stride_H + 1;
    int W_out = (input_W + 2 * padding_W - dilation_W * (kernel_W - 1) - 1) / stride_W + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = batch_size * out_channels * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    bool has_bias = bias.defined();
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        H_out,
        W_out,
        input_H,
        input_W,
        kernel_H,
        kernel_W,
        stride_H,
        stride_W,
        padding_H,
        padding_W,
        has_bias ? 1 : 0,
        has_bias ? bias.data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_H, int stride_W, int padding_H, int padding_W);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv_transpose2d.weight
        bias = self.conv_transpose2d.bias
        stride_H = self.conv_transpose2d.stride[0]
        stride_W = self.conv_transpose2d.stride[1]
        padding_H = self.conv_transpose2d.padding[0]
        padding_W = self.conv_transpose2d.padding[1]
        return conv_transpose_cuda.conv_transpose2d_cuda(x, weight, bias, stride_H, stride_W, padding_H, padding_W)