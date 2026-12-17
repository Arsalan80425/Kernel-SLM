import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Clamp
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose_clamp_kernel(
    const float* input, float* output,
    int batch_size, int in_channels,
    int out_channels, int input_depth, int input_height, int input_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float clamp_min, float clamp_max,
    int input_stride_b, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_b, int output_stride_c, int output_stride_d, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * input_depth * input_height * input_width;
    if (idx >= total_elements) return;

    int b = idx / (out_channels * input_depth * input_height * input_width);
    int rem = idx % (out_channels * input_depth * input_height * input_width);
    int c = rem / (input_depth * input_height * input_width);
    rem %= (input_depth * input_height * input_width);
    int id = rem / (input_height * input_width);
    int ih = rem % (input_height * input_width);
    int iw = ih % input_width;
    ih /= input_width;

    int od = id * stride_d + kernel_d / 2 - padding_d - output_padding_d;
    int oh = ih * stride_h + kernel_h / 2 - padding_h - output_padding_h;
    int ow = iw * stride_w + kernel_w / 2 - padding_w - output_padding_w;

    int input_idx = b * input_stride_b + c * input_stride_c + id * input_stride_d + ih * input_stride_h + iw * input_stride_w;
    float val = input[input_idx];
    val = fmaxf(clamp_min, fminf(val, clamp_max));
    output[output_idx] = val;
}

torch::Tensor conv_transpose_clamp_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    float clamp_min,
    float clamp_max
) {
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + output_padding + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + output_padding + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + output_padding + 1;

    auto output = torch::empty({input.size(0), input.size(1), output_depth, output_height, output_width}, input.options());
    int total_elements = output.numel();

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_clamp_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        input.size(1),
        output.size(1),
        input_depth,
        input_height,
        input_width,
        kernel_size,
        kernel_size,
        kernel_size,
        stride,
        stride,
        stride,
        padding,
        padding,
        padding,
        output_padding,
        output_padding,
        output_padding,
        clamp_min,
        clamp_max,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3),
        input.stride(4),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        output.stride(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_clamp_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, float clamp_min, float clamp_max);
"""

# Load CUDA extension
conv_transpose_clamp = load_inline(
    name='conv_transpose_clamp',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_clamp_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))

    def forward(self, x):
        x = self.avg_pool(x)
        x = conv_transpose_clamp.conv_transpose_clamp_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0],
            self.clamp_min,
            self.clamp_max
        )
        b, c, d, h, w = x.shape
        x = x.view(b, c, -1)
        x = torch.softmax(x, dim=2)
        x = x.view(b, c, d, h, w)
        x = x * self.scale
        return x