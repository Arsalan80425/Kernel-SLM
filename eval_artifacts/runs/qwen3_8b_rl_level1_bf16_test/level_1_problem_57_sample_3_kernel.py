import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input, const float* weight, float* output,
    int B, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding,
    int groups, bool bias, const float* bias_ptr
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int c_in_group = c_out * groups;
    int c_in = c_in_group % C_in;
    int g = c_in_group / C_in;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in_start = h_out * stride - kh;
        if (h_in_start < padding) h_in_start += output_padding;
        if (h_in_start >= H_in || h_in_start < 0) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in_start = w_out * stride - kw;
            if (w_in_start < padding) w_in_start += output_padding;
            if (w_in_start >= W_in || w_in_start < 0) continue;

            int input_idx = n * C_in * H_in * W_in +
                            c_in * H_in * W_in +
                            h_in_start * W_in +
                            w_in_start;

            int weight_idx = g * C_in * kernel_size * kernel_size +
                             c_in * kernel_size * kernel_size +
                             kh * kernel_size +
                             kw;

            sum += input[input_idx] * weight[weight_idx];
        }
    }

    if (bias) {
        sum += bias_ptr[c_out];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input, torch::Tensor weight,
    int stride, int padding, int output_padding,
    bool bias, torch::Tensor bias_ptr
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int C_out = weight.size(0);
    int kernel_size = weight.size(2);
    int groups = C_in / C_out;

    int H_out = (H_in + 2 * padding - kernel_size) / stride + output_padding + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + output_padding + 1;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int total_elements = B * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding, output_padding,
        groups, bias, bias_ptr.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input, torch::Tensor weight,
    int stride, int padding, int output_padding,
    bool bias, torch::Tensor bias_ptr
);
"""

# Load the CUDA extension
conv_transpose2d_ext = load_inline(
    name='conv_transpose2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_ext.conv_transpose2d_cuda(
            x, self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0], self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.bias is not None,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0)
        )