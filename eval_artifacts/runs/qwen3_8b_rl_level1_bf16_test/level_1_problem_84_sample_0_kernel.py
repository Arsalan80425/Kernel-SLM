import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose2d + Pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_pool_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int out_height,
    int out_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int pool_kernel_h,
    int pool_stride_h,
    int pool_pad_h,
    int pool_kernel_w,
    int pool_stride_w,
    int pool_pad_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * out_height * out_width;
    if (idx >= total_elements) return;

    int b = idx / (out_channels * out_height * out_width);
    int rem = idx % (out_channels * out_height * out_width);
    int c = rem / (out_height * out_width);
    rem = rem % (out_height * out_width);
    int h = rem / out_width;
    int w = rem % out_width;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int in_h_start = h * stride_h - padding_h + kh * dilation_h;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int in_w_start = w * stride_w - padding_w + kw * dilation_w;
            int in_h_end = in_h_start + kernel_h * dilation_h;
            int in_w_end = in_w_start + kernel_w * dilation_w;

            for (int pool_h = 0; pool_h < pool_kernel_h; ++pool_h) {
                int in_h_pool_start = in_h_start + pool_h * pool_stride_h - pool_pad_h;
                for (int pool_w = 0; pool_w < pool_kernel_w; ++pool_w) {
                    int in_w_pool_start = in_w_start + pool_w * pool_stride_w - pool_pad_w;

                    int in_h = in_h_pool_start;
                    while (in_h < in_h_end) {
                        int in_w = in_w_pool_start;
                        while (in_w < in_w_end) {
                            if (in_h >= 0 && in_w >= 0 && in_h < in_height && in_w < in_width) {
                                sum += input[b * in_channels * in_height * in_width + 
                                            c * in_height * in_width + 
                                            in_h * in_width + in_w];
                            }
                            in_w += pool_stride_w;
                        }
                        in_h += pool_stride_h;
                    }
                }
            }
        }
    }

    output[idx] = sum / (kernel_h * kernel_w * pool_kernel_h * pool_kernel_w);
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int pool_kernel_h,
    int pool_stride_h,
    int pool_pad_h,
    int pool_kernel_w,
    int pool_stride_w,
    int pool_pad_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);

    int out_height = (in_height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int out_width = (in_width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());

    int total_elements = batch_size * out_channels * out_height * out_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_height,
        in_width,
        out_channels,
        out_height,
        out_width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        pool_kernel_h,
        pool_stride_h,
        pool_pad_h,
        pool_kernel_w,
        pool_stride_w,
        pool_pad_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int out_channels, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int pool_kernel_h, int pool_stride_h, int pool_pad_h, int pool_kernel_w, int pool_stride_w, int pool_pad_w);
"""

# Load the CUDA extension
conv_transpose_pool = load_inline(
    name='conv_transpose_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_pool.conv_transpose_pool_cuda(
            x,
            self.conv2d.out_channels,
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1],
            1,
            1,
            0,
            1,
            1,
            0
        )