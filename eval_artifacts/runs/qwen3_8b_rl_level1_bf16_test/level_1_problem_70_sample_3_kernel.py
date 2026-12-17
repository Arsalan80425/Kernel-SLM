import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose3d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups,
    int M,
    int K,
    int N,
    int C,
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
    int rem = idx % (out_channels * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int start_d = d_out * stride - padding;
    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float sum = 0.0f;

    for (int g = 0; g < groups; ++g) {
        int c_in = c * groups + g;
        int c_out = c * groups + g;

        for (int kd = 0; kd < kernel_size; ++kd) {
            int d_in = start_d + kd * dilation;
            if (d_in < 0 || d_in >= D_in) continue;

            for (int kh = 0; kh < kernel_size; ++kh) {
                int h_in = start_h + kh * dilation;
                if (h_in < 0 || h_in >= H_in) continue;

                for (int kw = 0; kw < kernel_size; ++kw) {
                    int w_in = start_w + kw * dilation;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = n * in_channels * D_in * H_in * W_in +
                                   c_in * D_in * H_in * W_in +
                                   d_in * H_in * W_in +
                                   h_in * W_in +
                                   w_in;
                    float input_val = input[input_idx];

                    int weight_idx = c_out * K * K * K * C / groups +
                                     kd * K * K * C / groups +
                                     kh * K * C / groups +
                                     kw * C / groups +
                                     c_in;
                    float weight_val = weight[weight_idx];

                    sum += input_val * weight_val;
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int D_out = (D_in + 2 * padding - output_padding) / stride + 1;
    int H_out = (H_in + 2 * padding - output_padding) / stride + 1;
    int W_out = (W_in + 2 * padding - output_padding) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, D_out, H_out, W_out}, input.options());

    int total_elements = batch_size * out_channels * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        dilation,
        groups,
        input.size(0),
        kernel_size,
        kernel_size,
        kernel_size,
        input.size(1),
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
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, 
                                                    output_padding=output_padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.dilation[0],
            self.conv_transpose3d.groups
        )