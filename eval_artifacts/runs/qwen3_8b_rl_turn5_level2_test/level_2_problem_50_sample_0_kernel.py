import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d, scaling, average pooling, bias, and scaling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_conv_transpose_pool_kernel(
    const float* input, float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_batch, int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float scale1, float scale2,
    const float* bias,
    int bias_channels, int bias_depth, int bias_height, int bias_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_batch * output_channels * output_depth * output_height * output_width;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (output_channels * output_depth * output_height * output_width);
    int rem = idx % (output_channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    // Calculate input indices for each input channel
    float sum = 0.0f;
    for (int c_in = 0; c_in < input_channels; ++c_in) {
        int d_start = d_out * stride_d - padding_d;
        int h_start = h_out * stride_h - padding_h;
        int w_start = w_out * stride_w - padding_w;

        for (int kd = 0; kd < kernel_d; ++kd) {
            int d_in = d_start + kd;
            if (d_in < 0 || d_in >= input_depth) continue;

            for (int kh = 0; kh < kernel_h; ++kh) {
                int h_in = h_start + kh;
                if (h_in < 0 || h_in >= input_height) continue;

                for (int kw = 0; kw < kernel_w; ++kw) {
                    int w_in = w_start + kw;
                    if (w_in < 0 || w_in >= input_width) continue;

                    int input_idx = n * input_channels * input_depth * input_height * input_width +
                                   c_in * input_depth * input_height * input_width +
                                   d_in * input_height * input_width +
                                   h_in * input_width +
                                   w_in;
                    sum += input[input_idx];
                }
            }
        }
    }

    sum /= (kernel_d * kernel_h * kernel_w);
    sum *= scale1;
    sum += bias[c];
    sum *= scale2;

    int output_idx = n * output_channels * output_depth * output_height * output_width +
                    c * output_depth * output_height * output_width +
                    d_out * output_height * output_width +
                    h_out * output_width +
                    w_out;
    output[output_idx] = sum;
}

torch::Tensor fused_conv_transpose_pool_cuda(
    torch::Tensor input, int kernel_size, int stride, int padding,
    float scale1, float scale2,
    torch::Tensor bias
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        output.size(0), input_channels, output_depth, output_height, output_width,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        scale1, scale2,
        bias.const_data_ptr<float>(),
        input_channels, 1, 1, 1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
                                            float scale1, float scale2, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_pool_cuda'],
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
        return fused_ops.fused_conv_transpose_pool_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.scale1.item(),
            self.scale2.item(),
            self.bias
        )