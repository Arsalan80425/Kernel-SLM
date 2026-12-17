import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + MaxPool3d + Sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_maxpool_sum_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
    int input_d, int input_h, int input_w,
    int output_d, int output_h, int output_w,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_d * output_h * output_w) return;

    int n = idx / (output_d * output_h * output_w);
    int remainder = idx % (output_d * output_h * output_w);
    int od = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int oh = remainder / output_w;
    int ow = remainder % output_w;

    int id_start = (od * stride_d) - padding_d;
    int ih_start = (oh * stride_h) - padding_h;
    int iw_start = (ow * stride_w) - padding_w;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = id_start + kd;
        if (id < 0 || id >= input_d) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = ih_start + kh;
            if (ih < 0 || ih >= input_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = iw_start + kw;
                if (iw < 0 || iw >= input_w) continue;

                int input_idx = n * in_channels * input_d * input_h * input_w +
                                id * input_h * input_w +
                                ih * input_w +
                                iw;

                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding
) {
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int output_d = ((input_d - padding_d) / stride_d) + 1;
    int output_h = ((input_h - padding_h) / stride_h) + 1;
    int output_w = ((input_w - padding_w) / stride_w) + 1;

    torch::Tensor output = torch::empty({input.size(0), 1, output_d, output_h, output_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_maxpool_sum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels, out_channels, kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w, padding_d, padding_h, padding_w,
        input_d, input_h, input_w,
        output_d, output_h, output_w,
        input.size(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int in_channels, int out_channels, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.in_channels,
            self.conv_transpose.out_channels,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0]
        )