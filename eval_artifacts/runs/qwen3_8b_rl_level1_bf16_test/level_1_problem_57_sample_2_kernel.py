import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose_kernel(
    const float* input, 
    float* output, 
    const float* weight, 
    const float* bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int in_channels,
    int out_channels,
    int H_out,
    int W_out,
    int C_out,
    int B,
    int H_in,
    int W_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    int b = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;

    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    for (int ch = 0; ch < in_channels; ++ch) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = start_h + kh;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = start_w + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = b * in_channels * H_in * W_in + ch * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];

                int weight_idx = ch * out_channels + c_out;
                float weight_val = weight[weight_idx];

                sum += val * weight_val;
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    int output_idx = b * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - output_padding) / stride + output_padding;
    int W_out = (W_in + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({input.size(0), out_channels, H_out, W_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_transpose_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        output_padding,
        in_channels,
        out_channels,
        H_out,
        W_out,
        out_channels,
        input.size(0),
        H_in,
        W_in
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_ext.conv_transpose_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.kernel_size[0],
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0]
        )