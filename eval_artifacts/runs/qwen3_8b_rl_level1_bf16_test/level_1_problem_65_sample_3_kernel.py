```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    const float* bias,
    int N,
    int C_in,
    int C_out,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    bool has_bias,
    int groups
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Compute input indices
    int h_in = h_out * stride_h - kernel_h + padding_h;
    int w_in = w_out * stride_w - kernel_w + padding_w;

    int c_in = c_out * C_in / C_out;
    int g = c_out * groups / C_out;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_start = h_in - kh;
        if (h_start < 0 || h_start >= H_in) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_start = w_in - kw;
            if (w_start < 0 || w_start >= W_in) continue;

            int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_start * W_in + w_start;
            sum += input[input_idx] * weight[g * C_in * kernel_h * kernel_w + c_in * kernel_h * kernel_w + kh * kernel_w + kw];
        }
    }

    if (has_bias) sum += bias[g * C_out + c_out];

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
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    bool has_bias,
    int groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1 || !has_bias, "Bias must be 1D or not provided");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(1);
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        N, C_in, C_out, H_in, W_in, H_out, W_out,
        kernel_h, kernel_w, stride_h, stride_w,
        padding_h, padding_w, output_padding_h, output_padding_w,
        has_bias, groups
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
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    bool has_bias,
    int groups
);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, *kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride, self.stride
        padding_h, padding_w = self.padding, self.padding
        output_padding_h, output_padding_w = self.output_padding, self.output_padding
        has_bias = self.bias is not None

        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.weight,
            self.bias if has_bias else torch.empty(0),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h