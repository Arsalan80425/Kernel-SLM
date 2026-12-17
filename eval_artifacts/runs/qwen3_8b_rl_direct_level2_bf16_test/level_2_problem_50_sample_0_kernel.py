import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose + Scale + AvgPool + Bias + Scale
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_scale_avg_pool_bias_scale_kernel(
    const float* input, float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_size, int stride, int padding,
    float scale1, float scale2,
    const float* bias,
    int bias_channels, int bias_depth, int bias_height, int bias_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = input_batch * output_channels * output_depth * output_height * output_width;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input indices for each channel
    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int input_d = d * stride + k - padding;
        if (input_d < 0 || input_d >= input_depth) continue;
        for (int i = 0; i < kernel_size; ++i) {
            int input_h = h * stride + i - padding;
            if (input_h < 0 || input_h >= input_height) continue;
            for (int j = 0; j < kernel_size; ++j) {
                int input_w = w * stride + j - padding;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_idx = n * input_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;
                sum += input[input_idx];
            }
        }
    }

    // Apply operations
    float avg = sum / (kernel_size * kernel_size * kernel_size);
    avg *= scale1;
    avg += bias[c * bias_depth * bias_height * bias_width];
    avg *= scale2;

    int output_idx = n * output_channels * output_depth * output_height * output_width +
                     c * output_depth * output_height * output_width +
                     d * output_height * output_width +
                     h * output_width +
                     w;
    output[output_idx] = avg;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    float scale1,
    float scale2,
    torch::Tensor bias
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_channels = input_channels;
    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_scale_avg_pool_bias_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        kernel_size, stride, padding,
        scale1, scale2,
        bias.const_data_ptr<float>(),
        output_channels, 1, 1, 1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, float scale1, float scale2, torch::Tensor bias);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.avg_pool = nn.AvgPool3d(kernel_size=2)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.scale1.item(),
            self.scale2.item(),
            self.bias
        )