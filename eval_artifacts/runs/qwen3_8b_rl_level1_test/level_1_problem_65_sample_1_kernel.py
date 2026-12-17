import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for transposed 2D convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int H_out,
    int W_out,
    int C_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    bool bias_enabled,
    const float* bias,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    // Iterate over groups
    for (int g = 0; g < groups; ++g) {
        int c_in = c_out * groups + g;
        int input_offset = n * C_in * H_in * W_in + c_in * H_in * W_in;

        // Iterate over kernel elements
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = input_offset + h_in * W_in + w_in;
                sum += input[input_idx] * weight[g * C_out * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    output[idx] = (bias_enabled ? sum + bias[c_out] : sum);
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    bool bias_enabled = bias.defined();
    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_out, W_out, C_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        bias_enabled,
        bias_enabled ? bias.const_data_ptr<float>() : nullptr,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups
);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.output_padding[1],
            self.conv_transpose2d.groups
        )