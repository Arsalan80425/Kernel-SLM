import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int K_h,
    int K_w,
    int S_h,
    int S_w,
    int P_h,
    int P_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int b = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    float sum = 0.0f;

    // Calculate input window positions
    int h_start = h_out * S_h - P_h;
    int w_start = w_out * S_w - P_w;

    // Iterate over kernel window
    for (int kh = 0; kh < K_h; ++kh) {
        int h_in = h_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int kw = 0; kw < K_w; ++kw) {
            int w_in = w_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;

            int input_idx = b * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * weight[c_out * C_in * K_h * K_w + kh * K_w + kw];
        }
    }

    // Add bias if present
    if (bias) {
        sum += bias[c_out];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int K_h = kernel_h;
    int K_w = kernel_w;
    int S_h = stride_h;
    int S_w = stride_w;
    int P_h = padding_h;
    int P_w = padding_w;

    auto output = torch::empty({N, C_out, H_in * S_h - 2 * P_h + K_h, W_in * S_w - 2 * P_w + K_w}, input.options());

    int total_elements = N * C_out * output.size(2) * output.size(3);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, output.size(2), output.size(3),
        K_h, K_w, S_h, S_w, P_h, P_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
);
"""

# Load the CUDA extension
conv_transpose_extension = load_inline(
    name='conv_transpose_extension',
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
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        return conv_transpose_extension.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w
        )