import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_avg_pool_conv_transpose_clamp_kernel(
    const float* input, float* output,
    int input_depth, int input_height, int input_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int output_depth, int output_height, int output_width,
    int out_channels, int batch_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = batch_size * out_channels * output_depth * output_height * output_width;
    if (idx >= total_output_elements) return;

    int n = idx / (out_channels * output_depth * output_height * output_width);
    int remaining = idx % (out_channels * output_depth * output_height * output_width);
    int c = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    int start_d = d * stride_d - padding_d;
    int start_h = h * stride_h - padding_h;
    int start_w = w * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = start_d + kd;
        if (id < 0 || id >= input_depth) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = start_h + kh;
            if (ih < 0 || ih >= input_height) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = start_w + kw;
                if (iw < 0 || iw >= input_width) continue;
                int input_idx = n * input_depth * input_height * input_width + c * input_depth * input_height * input_width +
                                id * input_height * input_width + ih * input_width + iw;
                sum += input[input_idx];
            }
        }
    }

    float avg = sum / (kernel_d * kernel_h * kernel_w);
    int output_idx = n * out_channels * output_depth * output_height * output_width +
                     c * output_depth * output_height * output_width +
                     d * output_height * output_width + h * output_width + w;
    output[output_idx] = avg;
}

__global__ void fused_softmax_clamp_scale_kernel(
    const float* input, float* output,
    const float* scale, int B, int C, int D, int H, int W, int DHW) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = B * C * D * H * W;
    if (idx >= total_output_elements) return;

    int batch = idx / (C * D * H * W);
    int remaining = idx % (C * D * H * W);
    int channel = remaining / (D * H * W);
    remaining %= (D * H * W);
    int d = remaining / (H * W);
    remaining %= (H * W);
    int h = remaining / W;
    int w = remaining % W;

    int input_idx = batch * C * D * H * W + channel * D * H * W + d * H * W + h * W + w;
    float val = input[input_idx];
    val = fmaxf(fminf(val, scale[0]), 0.0f);
    output[input_idx] = val;
}

torch::Tensor fused_avg_pool_conv_transpose_clamp_cuda(
    torch::Tensor input, int kernel_size, int stride, int padding, int output_padding) {

    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int output_depth = (input_depth + 2 * padding - kernel_size + output_padding) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size + output_padding) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size + output_padding) / stride + 1;

    torch::Tensor output = torch::empty({input.size(0), input.size(1), output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_avg_pool_conv_transpose_clamp_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(), output.mutable_data_ptr<float>(),
        input_depth, input_height, input_width,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        output_padding, output_padding, output_padding,
        output_depth, output_height, output_width,
        input.size(1), input.size(0)
    );

    return output;
}

torch::Tensor fused_softmax_clamp_scale_cuda(
    torch::Tensor input, torch::Tensor scale) {

    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int DHW = D * H * W;

    torch::Tensor output = torch::empty_like(input);

    int total_elements = B * C * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_softmax_clamp_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(), output.mutable_data_ptr<float>(),
        scale.const_data_ptr<float>(), B, C, D, H, W, DHW
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_avg_pool_conv_transpose_clamp_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding);
torch::Tensor fused_softmax_clamp_scale_cuda(torch::Tensor input, torch::Tensor scale);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_avg_pool_conv_transpose_clamp_cuda', 'fused_softmax_clamp_scale_cuda'],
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
        x = fused_ops.fused_avg_pool_conv_transpose_clamp_cuda(x, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0], self.conv_transpose.output_padding[0])
        x = fused_ops.fused_softmax_clamp_scale_cuda(x, self.scale)
        return x