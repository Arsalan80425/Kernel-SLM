import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ConvTranspose2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    int B,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool has_bias,
    const float* bias
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= B * C_out * H_out * W_out) return;

    int n = index / (C_out * H_out * W_out);
    int remaining = index % (C_out * H_out * W_out);
    int c = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int i = remaining / W_out;
    int j = remaining % W_out;

    int group_size = C_in / groups;
    int c_in = c % group_size;
    int g = c / group_size;

    float sum = 0.0f;

    for (int di = -padding; di <= H_in + padding; di += stride) {
        for (int dj = -padding; dj <= W_in + padding; dj += stride) {
            int ni = n;
            int ci = c_in + g * group_size;
            int hi = i + di;
            int wj = j + dj;

            if (hi >= 0 && hi < H_in && wj >= 0 && wj < W_in) {
                int input_idx = ni * C_in * H_in * W_in + ci * H_in * W_in + hi * W_in + wj;
                sum += input[input_idx];
            }
        }
    }

    if (has_bias) sum += bias[c];

    int output_idx = n * C_out * H_out * W_out + c * H_out * W_out + i * W_out + j;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool has_bias,
    torch::Tensor bias
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = groups * kernel_size * kernel_size;

    torch::Tensor output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C_in, H_in, W_in, C_out, H_out, W_out,
        kernel_size, stride, padding, output_padding, groups,
        has_bias, bias.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups, bool has_bias, torch::Tensor bias);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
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
        kernel_size = self.conv_transpose2d.kernel_size[0]
        stride = self.conv_transpose2d.stride[0]
        padding = self.conv_transpose2d.padding[0]
        output_padding = self.conv_transpose2d.output_padding[0]
        groups = self.conv_transpose2d.groups
        has_bias = self.conv_transpose2d.bias is not None

        return fused_ops.conv_transpose2d_cuda(
            x,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            has_bias,
            self.conv_transpose2d.bias if has_bias else torch.tensor([])
        )