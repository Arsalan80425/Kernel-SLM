import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups,
    int batch_size,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * D_out * H_out * W_out) return;

    int n = idx / (out_channels * D_out * H_out * W_out);
    int remaining = idx % (out_channels * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in_group = c % groups;
    int c_out_group = c / groups;

    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;

    for (int k = 0; k < kernel_size; ++k) {
        int d_in = d_start + k * dilation;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_start + j * dilation;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int i = 0; i < kernel_size; ++i) {
                int w_in = w_start + i * dilation;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * in_channels * D_in * H_in * W_in +
                                c_in_group * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                sum += input[input_idx] * weight[c_out_group * in_channels * kernel_size * kernel_size * kernel_size +
                                                 c_in_group * kernel_size * kernel_size * kernel_size +
                                                 k * kernel_size * kernel_size +
                                                 j * kernel_size +
                                                 i];
            }
        }
    }

    if (bias) {
        sum += bias[c_out_group];
    }

    int output_idx = n * out_channels * D_out * H_out * W_out +
                     c_out_group * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;

    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({input.size(0), out_channels, D_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        dilation,
        groups,
        input.size(0),
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int dilation, int groups);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                                                  stride=stride, padding=padding, output_padding=output_padding, 
                                                  dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.dilation[0],
            self.conv_transpose3d.groups
        )