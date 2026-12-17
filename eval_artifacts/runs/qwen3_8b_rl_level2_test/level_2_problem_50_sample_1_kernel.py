import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Pooling + Scaling + Bias
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_transpose_pool_scale_bias_kernel(
    const float* input, const float* scale1, float* output, const float* bias,
    float scale2, int batch_size, int in_channels, int input_depth, int input_height, int input_width,
    int out_channels, int output_depth, int output_height, int output_width,
    int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x;
    int batch = idx / (out_channels * output_depth * output_height * output_width);
    int rem = idx % (out_channels * output_depth * output_height * output_width);
    int channel = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    int start_d_in = d_out * stride - padding;
    int start_h_in = h_out * stride - padding;
    int start_w_in = w_out * stride - padding;

    float sum = 0.0f;

    for (int kd = -padding; kd <= kernel_size - padding; ++kd) {
        int d_in = start_d_in + kd;
        if (d_in < 0 || d_in >= input_depth) continue;

        for (int kh = -padding; kh <= kernel_size - padding; ++kh) {
            int h_in = start_h_in + kh;
            if (h_in < 0 || h_in >= input_height) continue;

            for (int kw = -padding; kw <= kernel_size - padding; ++kw) {
                int w_in = start_w_in + kw;
                if (w_in < 0 || w_in >= input_width) continue;

                int input_idx = batch * in_channels * input_depth * input_height * input_width +
                                channel * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h_in * input_width +
                                w_in;

                sum += input[input_idx];
            }
        }
    }

    float avg = sum / (kernel_size * kernel_size * kernel_size);
    int bias_idx = channel * output_depth * output_height * output_width + d_out * output_height * output_width + h_out * output_width + w_out;
    output[idx] = (avg * scale1) + bias[bias_idx];
    output[idx] *= scale2;
}

torch::Tensor fused_cuda(
    torch::Tensor input, torch::Tensor scale1, torch::Tensor bias,
    float scale2, int kernel_size, int stride, int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int out_channels = scale1.size(0);
    int output_depth = input_depth * stride - 2 * padding;
    int output_height = input_height * stride - 2 * padding;
    int output_width = input_width * stride - 2 * padding;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int num_blocks = batch_size * out_channels * output_depth * output_height * output_width;
    fused_conv_transpose_pool_scale_bias_kernel<<<num_blocks, 1>>>(
        input.data_ptr<float>(), scale1.data_ptr<float>(), output.data_ptr<float>(), bias.data_ptr<float>(),
        scale2, batch_size, in_channels, input_depth, input_height, input_width,
        out_channels, output_depth, output_height, output_width,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(torch::Tensor input, torch::Tensor scale1, torch::Tensor bias, float scale2, int kernel_size, int stride, int padding);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.avg_pool = nn.AvgPool3d(kernel_size=2)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        return fused_ops.fused_cuda(
            x, self.scale1, self.bias, self.scale2.item(), 
            self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0]
        )