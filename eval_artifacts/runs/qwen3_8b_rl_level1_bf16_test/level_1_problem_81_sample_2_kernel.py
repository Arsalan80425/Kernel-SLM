import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    const float* bias,
    int height_out,
    int width_out,
    int height_in,
    int width_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height_out * width_out;
    if (idx >= total_elements) return;

    // Decompose index into n, c_out, i, j
    int n = idx / (out_channels * height_out * width_out);
    int rem = idx % (out_channels * height_out * width_out);
    int c_out = rem / (height_out * width_out);
    rem %= (height_out * width_out);
    int i = rem / width_out;
    int j = rem % width_out;

    float sum = 0.0f;

    // Calculate input kernel positions
    int kernel_h_start = (i * stride - padding) / dilation;
    int kernel_w_start = (j * stride - padding) / dilation;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = kernel_h_start + kh * dilation;
        if (h_in < 0 || h_in >= height_in) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = kernel_w_start + kw * dilation;
            if (w_in < 0 || w_in >= width_in) continue;

            // Calculate input channel index
            int c_in = c_out * in_channels / out_channels;
            int c_out_idx = c_out % out_channels;
            int c_in_idx = (c_out_idx * in_channels) / out_channels;

            // Calculate weight offset
            int weight_offset = c_in_idx * out_channels * kernel_size * kernel_size 
                              + c_out_idx * kernel_size * kernel_size 
                              + kh * kernel_size 
                              + kw;

            sum += input[n * in_channels * height_in * width_in 
                      + c_in_idx * height_in * width_in 
                      + h_in * width_in 
                      + w_in] * weight[weight_offset];
        }
    }

    if (has_bias) {
        sum += bias[c_out];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    torch::Tensor bias
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);
    int kernel_size = weight.size(2);

    int height_out = (height_in - 1) * stride + kernel_size - 2 * padding - dilation * (kernel_size - 1) + 1;
    int width_out = (width_in - 1) * stride + kernel_size - 2 * padding - dilation * (kernel_size - 1) + 1;

    auto output = torch::empty({batch_size, weight.size(0), height_out, width_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        weight.size(0),
        kernel_size,
        stride,
        padding,
        dilation,
        has_bias,
        bias.data_ptr<float>(),
        height_out,
        width_out,
        height_in,
        width_in
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation, bool has_bias, torch::Tensor bias);
"""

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
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.dilation[0],
            self.conv_transpose2d.bias is not None,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0)
        )