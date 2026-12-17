import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + LeakyReLU + Mul + LeakyReLU + MaxPool
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_leaky_relu_mul_leaky_relu_maxpool_kernel(
    const float* input, const float* weight, float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float negative_slope) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = output_batch * output_channels * output_depth * output_height * output_width;
    if (idx >= total_output_elements) return;

    // Calculate output indices
    int output_batch_idx = idx / (output_channels * output_depth * output_height * output_width);
    int remaining = idx % (output_channels * output_depth * output_height * output_width);
    int output_channel_idx = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int output_depth_idx = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int output_height_idx = remaining / output_width;
    int output_width_idx = remaining % output_width;

    // Calculate input indices
    int input_depth_start = output_depth_idx * stride_d - padding_d;
    int input_height_start = output_height_idx * stride_h - padding_h;
    int input_width_start = output_width_idx * stride_w - padding_w;

    // Apply output padding
    input_depth_start += output_padding_d;
    input_height_start += output_padding_h;
    input_width_start += output_padding_w;

    // Check if input indices are within bounds
    if (input_depth_start < 0 || input_height_start < 0 || input_width_start < 0 ||
        input_depth_start + kernel_d > input_depth || input_height_start + kernel_h > input_height ||
        input_width_start + kernel_w > input_width) {
        output[idx] = 0.0f;
        return;
    }

    // Compute sum for ConvTranspose
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_d = input_depth_start + kd;
                int input_h = input_height_start + kh;
                int input_w = input_width_start + kw;
                int input_idx = output_batch_idx * input_channels * input_depth * input_height * input_width +
                                output_channel_idx * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;
                sum += input[input_idx];
            }
        }
    }

    // Apply first LeakyReLU
    float leaky_relu_val = sum > 0 ? sum : sum * negative_slope;

    // Multiply by weight
    int weight_idx = output_channel_idx * kernel_d * kernel_h * kernel_w;
    float weight_val = weight[weight_idx];

    // Apply second LeakyReLU
    float final_val = leaky_relu_val * weight_val > 0 ? leaky_relu_val * weight_val : leaky_relu_val * weight_val * negative_slope;

    // Apply MaxPool
    int pool_start_d = output_depth_idx / 2;
    int pool_start_h = output_height_idx / 2;
    int pool_start_w = output_width_idx / 2;

    float max_val = -INFINITY;
    for (int pd = 0; pd < 2; ++pd) {
        for (int ph = 0; ph < 2; ++ph) {
            for (int pw = 0; pw < 2; ++pw) {
                int pool_d = pool_start_d + pd;
                int pool_h = pool_start_h + ph;
                int pool_w = pool_start_w + pw;

                int input_idx = output_batch_idx * input_channels * input_depth * input_height * input_width +
                                output_channel_idx * input_depth * input_height * input_width +
                                pool_d * input_height * input_width +
                                pool_h * input_width +
                                pool_w;
                max_val = fmaxf(max_val, final_val * input[input_idx]);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, int kernel_d, int kernel_h, int kernel_w,
                            int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                            int output_padding_d, int output_padding_h, int output_padding_w, float negative_slope) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - padding_d - output_padding_d) / stride_d + 1;
    int output_height = (input_height - padding_h - output_padding_h) / stride_h + 1;
    int output_width = (input_width - padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({input_batch, weight.size(0), output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_leaky_relu_mul_leaky_relu_maxpool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        negative_slope
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, int kernel_d, int kernel_h, int kernel_w,
                            int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                            int output_padding_d, int output_padding_h, int output_padding_w, float negative_slope);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.max_pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x):
        kernel_d = self.conv_transpose.kernel_size[0]
        kernel_h = self.conv_transpose.kernel_size[1]
        kernel_w = self.conv_transpose.kernel_size[2]
        stride_d = self.conv_transpose.stride[0]
        stride_h = self.conv_transpose.stride[1]
        stride_w = self.conv_transpose.stride[2]
        padding_d = self.conv_transpose.padding[0]
        padding_h = self.conv_transpose.padding[1]
        padding_w = self.conv_transpose.padding[2]
        output_padding_d = self.conv_transpose.output_padding[0]
        output_padding_h = self.conv_transpose.output_padding[1]
        output_padding_w = self.conv_transpose.output_padding[2]
        negative_slope = self.leaky_relu.negative_slope

        return fused_ops.fused_ops_cuda(
            x, self.multiplier, kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w, padding_d, padding_h, padding_w,
            output_padding_d, output_padding_h, output_padding_w, negative_slope
        )