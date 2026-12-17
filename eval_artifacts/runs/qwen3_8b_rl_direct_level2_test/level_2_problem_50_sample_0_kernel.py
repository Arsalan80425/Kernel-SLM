import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose3d, scaling, average pooling, bias, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_avg_pool_bias_scale_kernel(
    const float* input, float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_size, int stride, int padding,
    float scale1, float scale2,
    const float* bias,
    int bias_channels, int bias_depth, int bias_height, int bias_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int batch = idx / (output_channels * output_depth * output_height * output_width);
    int remaining = idx % (output_channels * output_depth * output_height * output_width);
    int channel = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int depth_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int height_out = remaining / output_width;
    int width_out = remaining % output_width;

    // Calculate input indices for ConvTranspose3d
    int input_depth_start = depth_out * stride - padding;
    int input_height_start = height_out * stride - padding;
    int input_width_start = width_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int input_depth_idx = input_depth_start + kd;
        if (input_depth_idx < 0 || input_depth_idx >= input_depth) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_height_idx = input_height_start + kh;
            if (input_height_idx < 0 || input_height_idx >= input_height) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_width_idx = input_width_start + kw;
                if (input_width_idx < 0 || input_width_idx >= input_width) continue;

                int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                channel * input_depth * input_height * input_width +
                                input_depth_idx * input_height * input_width +
                                input_height_idx * input_width +
                                input_width_idx;
                sum += input[input_idx];
            }
        }
    }

    // Apply average pooling, scaling, bias, and final scaling
    float avg = sum / (kernel_size * kernel_size * kernel_size);
    float scaled = avg * scale1;
    scaled += bias[channel];
    scaled *= scale2;

    // Calculate output index
    int output_idx = batch * output_channels * output_depth * output_height * output_width +
                     channel * output_depth * output_height * output_width +
                     depth_out * output_height * output_width +
                     height_out * output_width +
                     width_out;
    output[output_idx] = scaled;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
                            float scale1, float scale2, torch::Tensor bias) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = input_batch * input_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_avg_pool_bias_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        kernel_size, stride, padding,
        scale1, scale2,
        bias.data_ptr<float>(),
        input_channels, 1, 1, 1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
                            float scale1, float scale2, torch::Tensor bias);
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