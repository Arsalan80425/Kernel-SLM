import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int out_height,
    int out_width,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * out_height * out_width) return;

    int n = idx / (out_channels * out_height * out_width);
    int remaining = idx % (out_channels * out_height * out_width);
    int c_out = remaining / (out_height * out_width);
    remaining %= (out_height * out_width);
    int i_out = remaining / out_width;
    int j_out = remaining % out_width;

    int c_in = c_out * groups;
    int c_in_group = c_out % groups;

    int kernel_h_start = i_out * stride - dilation * (kernel_size - 1) - padding;
    int kernel_w_start = j_out * stride - dilation * (kernel_size - 1) - padding;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int i_in = kernel_h_start + kh * dilation;
        if (i_in < 0 || i_in >= in_height) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int j_in = kernel_w_start + kw * dilation;
            if (j_in < 0 || j_in >= in_width) continue;

            int input_idx = n * in_channels * in_height * in_width +
                            c_in_group * in_height * in_width +
                            i_in * in_width +
                            j_in;
            sum += input[input_idx];
        }
    }

    int output_idx = n * out_channels * out_height * out_width +
                     c_out * out_height * out_width +
                     i_out * out_width +
                     j_out;
    output[output_idx] = sum / kernel_size;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    auto output = torch::empty({input.size(0), kernel_size * kernel_size, input.size(2) * stride, input.size(3) * stride}, input.options());
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);
    int out_channels = kernel_size * kernel_size;
    int out_height = in_height * stride + 2 * padding;
    int out_width = in_width * stride + 2 * padding;

    int total_elements = batch_size * out_channels * out_height * out_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_height,
        in_width,
        out_channels,
        out_height,
        out_width,
        kernel_size,
        stride,
        padding,
        dilation,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int groups);
"""

# Compile and load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(x, self.conv_transpose2d.kernel_size[0], self.conv_transpose2d.stride[0], self.conv_transpose2d.padding[0], self.conv_transpose2d.dilation[0], self.conv_transpose2d.groups)