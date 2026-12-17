import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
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
    bool bias_enabled,
    const float* bias,
    const float* weight_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * out_height * out_width;
    if (idx >= total_elements) return;

    // Calculate output indices
    int b = idx / (out_channels * out_height * out_width);
    int c_out = (idx / (out_height * out_width)) % out_channels;
    int h_out = (idx / out_width) % out_height;
    int w_out = idx % out_width;

    // Calculate input indices
    int k = kernel_size / 2;
    int h_in_start = h_out * stride - k * dilation - padding;
    int w_in_start = w_out * stride - k * dilation - padding;

    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int i = 0; i < kernel_size; ++i) {
            int h_in = h_in_start + i * dilation;
            for (int j = 0; j < kernel_size; ++j) {
                int w_in = w_in_start + j * dilation;
                if (h_in >= 0 && h_in < in_height && w_in >= 0 && w_in < in_width) {
                    int input_idx = b * in_channels * in_height * in_width + c_in * in_height * in_width + h_in * in_width + w_in;
                    float val = input[input_idx];
                    if (bias_enabled) val += bias[c_in];
                    sum += val * weight[c_out * in_channels * kernel_size * kernel_size + c_in * kernel_size * kernel_size + i * kernel_size + j];
                }
            }
        }
    }
    if (bias_enabled) sum += weight_bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    bool bias_enabled,
    torch::Tensor bias,
    torch::Tensor weight_bias
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int out_height = (in_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int out_width = (in_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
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
        bias_enabled,
        bias.data_ptr<float>(),
        weight_bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    bool bias_enabled,
    torch::Tensor bias,
    torch::Tensor weight_bias
);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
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
        weight = self.conv_transpose2d.weight
        bias = self.conv_transpose2d.bias
        bias_enabled = self.conv_transpose2d.bias is not None
        weight_bias = torch.zeros_like(weight) if bias_enabled else torch.empty(0)
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x,
            weight,
            self.conv_transpose2d.stride,
            self.conv_transpose2d.padding,
            self.conv_transpose2d.dilation,
            bias_enabled,
            bias,
            weight_bias
        )