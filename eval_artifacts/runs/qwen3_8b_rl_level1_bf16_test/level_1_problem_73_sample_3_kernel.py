```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding,
    int groups,
    const float* weight,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;

    // Iterate over kernel elements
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
                int c_in = (c_out * C) / C_out + (groups == 1 ? 0 : (n * groups + c_out / C_out) % groups * C / C_out);
                int input_idx = n * C_in * D_in * H_in * W_in + c_in * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[c_out * C_in * kernel_size * kernel_size * kernel_size + kd * kernel_size * kernel_size + kh * kernel_size + kw];
            }
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[c_out];
    }

    // Write to output
    int output_idx = n * C_out * D_out * H_out * W_out + c_out * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    int C_out,
    torch::Tensor weight,
    torch::Tensor bias
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], D_in = sizes[2], H_in = sizes[3], W_in = sizes[4];

    auto output = torch::empty({N, C_out, D_in * stride + 2 * padding - kernel_size + output_padding, H_in * stride + 2 * padding - kernel_size + output_padding, W_in * stride + 2 * padding - kernel_size + output_padding}, input.options());

    int total_elements = N * C_out * output.size(2) * output.size(3) * output.size(4);
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, output.size(2), output.size(3), output.size(4),
        kernel_size, stride, padding,
        groups,
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int groups, int C_out, torch::Tensor weight, torch::Tensor bias);
"""

# Load CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.groups = groups
        self.C_out = out_channels
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.groups,
            self.C_out,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([])