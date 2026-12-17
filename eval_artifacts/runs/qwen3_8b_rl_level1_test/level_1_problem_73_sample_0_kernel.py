import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input, const float* weight, float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding,
    int groups, bool has_bias, const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose idx into output dimensions
    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input dimensions and kernel offsets
    int c_in = c_out * groups;
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;

    // Loop over kernel elements
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                // Calculate input channel index
                int c_in_idx = c_in / groups;
                int c_in_group = c_in % groups;

                // Calculate weight index
                int weight_idx = c_out * C * kernel_size * kernel_size * kernel_size +
                                 c_in_group * kernel_size * kernel_size * kernel_size +
                                 kd * kernel_size * kernel_size +
                                 kh * kernel_size +
                                 kw;

                // Calculate input index
                int input_idx = n * C * D_in * H_in * W_in +
                                c_in_idx * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    // Apply bias if present
    if (has_bias) {
        sum += bias[c_out];
    }

    // Write output
    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (C_out, C_in/g, k, k, k)");
    TORCH_CHECK((input.size(1) % weight.size(1)) == 0, "Channel mismatch");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int C_in_per_group = weight.size(1);
    int kernel_size_d = kernel_size;
    int kernel_size_h = kernel_size;
    int kernel_size_w = kernel_size;

    int D_out = (D_in + 2 * padding - kernel_size_d) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size_h) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size_w) / stride + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding,
        C_in_per_group, bias.defined(), bias.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv_transpose3d.kernel_size[0]
        stride = self.conv_transpose3d.stride[0]
        padding = self.conv_transpose3d.padding[0]
        return conv_transpose3d.conv_transpose3d_cuda(
            x, self.conv_transpose3d.weight, self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            kernel_size, stride, padding
        )