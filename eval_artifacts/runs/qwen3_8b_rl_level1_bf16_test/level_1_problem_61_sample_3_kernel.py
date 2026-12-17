import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int M, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_in_group = c_out / groups;
    int c_in = c_in_group * C_in / groups;

    float sum = 0.0f;

    for (int d_in = 0; d_in < kernel_size; ++d_in) {
        int d_start = d_out * stride - padding - d_in;
        if (d_start < 0 || d_start >= D_in) continue;

        for (int h_in = 0; h_in < kernel_size; ++h_in) {
            int h_start = h_out * stride - padding - h_in;
            if (h_start < 0 || h_start >= H_in) continue;

            for (int w_in = 0; w_in < kernel_size; ++w_in) {
                int w_start = w_out * stride - padding - w_in;
                if (w_start < 0 || w_start >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_start * H_in * W_in +
                                h_start * W_in +
                                w_start;

                if (input_idx >= 0 && input_idx < n * C_in * D_in * H_in * W_in) {
                    float val = input[input_idx];
                    sum += val * weight[c_in_group * C_out * kernel_size * kernel_size * kernel_size +
                                        c_out * kernel_size * kernel_size +
                                        d_in * kernel_size * kernel_size +
                                        h_in * kernel_size +
                                        w_in];
                }
            }
        }
    }

    sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int M = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({M, C_out, D_out, H_out, W_out}, input.options());

    int num_elements = M * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, output_padding,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.groups
        )