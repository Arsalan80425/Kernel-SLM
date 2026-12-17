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
    int input_channels,
    int output_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = output_channels * output_h * output_w * batch_size;
    if (idx >= total_output_elements) return;

    // Calculate output indices
    int batch = idx / (output_channels * output_h * output_w);
    int remaining = idx % (output_channels * output_h * output_w);
    int ch = remaining / (output_h * output_w);
    int remaining2 = remaining % (output_h * output_w);
    int h_out = remaining2 / output_w;
    int w_out = remaining2 % output_w;

    // Calculate input window
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;
    int h_in_end = h_in_start + kernel_h;
    int w_in_end = w_in_start + kernel_w;

    // Apply dilation
    h_in_start += (dilation_h - 1) * (h_in_start / dilation_h);
    w_in_start += (dilation_w - 1) * (w_in_start / dilation_w);
    h_in_end += (dilation_h - 1) * (h_in_end / dilation_h);
    w_in_end += (dilation_w - 1) * (w_in_end / dilation_w);

    // Clamp window to valid range
    h_in_start = max(0, h_in_start);
    w_in_start = max(0, w_in_start);
    h_in_end = min(input_h, h_in_end);
    w_in_end = min(input_w, w_in_end);

    float sum = 0.0f;
    for (int i = h_in_start; i < h_in_end; i += dilation_h) {
        for (int j = w_in_start; j < w_in_end; j += dilation_w) {
            int input_h_idx = i;
            int input_w_idx = j;
            int input_ch_idx = ch / groups;
            int weight_idx = (ch % groups) * input_channels + input_ch_idx;
            sum += input[batch * input_channels * input_h * input_w + input_ch_idx * input_h * input_w + input_h_idx * input_w + input_w_idx] *
                   weight[weight_idx * kernel_h * kernel_w + (i - h_in_start) * kernel_w + (j - w_in_start)];
        }
    }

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
    int dilation_h,
    int dilation_w,
    int groups
) {
    int input_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int batch_size = input.size(0);

    int output_h = (input_h + 2 * padding_h - output_padding_h) / stride_h;
    int output_w = (input_w + 2 * padding_w - output_padding_w) / stride_w;
    int output_channels = weight.size(0);

    torch::Tensor output = torch::empty({batch_size, output_channels, output_h, output_w}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        dilation_h,
        dilation_w,
        groups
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
    int dilation_h,
    int dilation_w,
    int groups
);
"""

# Compile and load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, 
            output_padding=output_padding, dilation=dilation, groups=groups, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        dilation_h, dilation_w = self.conv_transpose2d.dilation
        groups = self.conv_transpose2d.groups
        
        weight = self.conv_transpose2d.weight
        bias = self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0)
        
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x, weight, bias,
            kernel_h, kernel_w,
            stride_h, stride_w,
            padding_h, padding_w,
            output_padding_h, output_padding_w,
            dilation_h, dilation_w,
            groups
        )