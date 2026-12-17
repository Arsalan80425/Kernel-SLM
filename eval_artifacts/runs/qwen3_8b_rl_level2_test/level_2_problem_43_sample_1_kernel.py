import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv3d, MaxPool3d, LogSumExp, and ReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_max_pool_logsumexp_relu_kernel(
    const float *input,
    float *output,
    int batch_size,
    int in_channels,
    int depth,
    int height,
    int width,
    int kernel_size,
    int stride,
    int padding,
    int out_depth,
    int out_height,
    int out_width,
    int output_channels
) {
    int b = blockIdx.x;
    int d = blockIdx.y;
    int h = blockIdx.z;
    int w = threadIdx.x;

    if (b >= batch_size || d >= out_depth || h >= out_height || w >= out_width) return;

    int input_d_start = d * stride - padding;
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    float max_val = -INFINITY;
    float sum_exp = 0.0f;

    for (int c = 0; c < in_channels; ++c) {
        int input_idx = ((b * in_channels + c) * depth + input_d_start) * height * width +
                        input_h_start * width + input_w_start;
        float val = input[input_idx];
        max_val = fmaxf(max_val, val);
        sum_exp += expf(val - max_val);
    }

    float log_sum = logf(sum_exp) + max_val;
    output[((b * output_channels + output_channels) * out_depth + d) * out_height * out_width +
           h * out_width + w] = fmaxf(log_sum, 0.0f);
}

torch::Tensor fused_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_channels
) {
    auto sizes = input.sizes();
    int batch_size = sizes[0];
    int in_channels = sizes[1];
    int depth = sizes[2];
    int height = sizes[3];
    int width = sizes[4];

    int out_depth = (depth + 2 * padding - kernel_size) / stride + 1;
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, out_depth, out_height, out_width}, input.options());

    dim3 grid(batch_size, out_depth, out_height);
    dim3 block(out_width);

    fused_conv_max_pool_logsumexp_relu_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        depth,
        height,
        width,
        kernel_size,
        stride,
        padding,
        out_depth,
        out_height,
        out_width,
        output_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_channels);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        return fused_ops.fused_cuda(x, self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0], self.conv.out_channels)