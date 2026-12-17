import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 2D convolution
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int M, int K, int H, int W,
    int C_in, int H_in, int W_in,
    int kernel_H, int kernel_W,
    int stride_H, int stride_W,
    int padding_H, int padding_W,
    int dilation_H, int dilation_W,
    bool has_bias,
    float* bias,
    int N_out, int C_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_out * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int h_in_start = h_out * stride_H - padding_H;
    int w_in_start = w_out * stride_W - padding_W;

    float sum = 0.0f;

    for (int k_h = 0; k_h < kernel_H; ++k_h) {
        int h_in = h_in_start + k_h * dilation_H;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int k_w = 0; k_w < kernel_W; ++k_w) {
            int w_in = w_in_start + k_w * dilation_W;
            if (w_in < 0 || w_in >= W_in) continue;

            int c_in = c_out % K;
            int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * weight[c_out * K * kernel_H * kernel_W + k_h * kernel_W + k_w];
        }
    }

    if (has_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_H,
    int stride_W,
    int padding_H,
    int padding_W,
    int dilation_H,
    int dilation_W
) {
    int N_in = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int K = weight.size(0);
    int C_out = K;
    int H_out = (H_in + 2 * padding_H - dilation_H * (kernel_H - 1) - 1) / stride_H + 1;
    int W_out = (W_in + 2 * padding_W - dilation_W * (kernel_W - 1) - 1) / stride_W + 1;

    auto output = torch::empty({N_in, C_out, H_out, W_out}, input.options());

    int total_elements = N_in * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N_in, K, H_in, W_in,
        C_in, H_in, W_in,
        kernel_H, kernel_W,
        stride_H, stride_W,
        padding_H, padding_W,
        dilation_H, dilation_W,
        bias.defined(),
        bias.data_ptr<float>(),
        N_in, C_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_H, int stride_W, int padding_H, int padding_W, int dilation_H, int dilation_W);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_H, kernel_W = self.conv2d.kernel_size
        stride_H, stride_W = self.conv2d.stride
        padding_H, padding_W = self.conv2d.padding
        dilation_H, dilation_W = self.conv2d.dilation

        return conv2d_extension.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            stride_H,
            stride_W,
            padding_H,
            padding_W,
            dilation_H,
            dilation_W
        )