import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Scale + BatchNorm + GlobalAvgPool3d
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_scale_batchnorm_avgpool3d_kernel(
    const float* input,
    float* output,
    const float* conv_weight,
    const float* conv_bias,
    const float* batchnorm_weight,
    const float* batchnorm_bias,
    const float* batchnorm_running_mean,
    const float* batchnorm_running_var,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width,
    int kernel_size,
    float scale_factor,
    float eps,
    int conv_stride,
    int conv_pad,
    int conv_dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels) return;

    int batch = idx / output_channels;
    int channel = idx % output_channels;

    float sum = 0.0f;

    for (int d = 0; d < output_depth; ++d) {
        for (int h = 0; h < output_height; ++h) {
            for (int w = 0; w < output_width; ++w) {
                int input_d = d * conv_stride - conv_pad;
                int input_h = h * conv_stride - conv_pad;
                int input_w = w * conv_stride - conv_pad;

                if (input_d >= 0 && input_d < input_depth &&
                    input_h >= 0 && input_h < input_height &&
                    input_w >= 0 && input_w < input_width) {
                    
                    int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                    channel * input_depth * input_height * input_width +
                                    input_d * input_height * input_width +
                                    input_h * input_width +
                                    input_w;
                    
                    float val = input[input_idx];
                    val = val * conv_weight[channel * input_channels + input_d * input_height * input_width + input_h * input_width + input_w];
                    val += conv_bias[channel];
                    val *= scale_factor;

                    float mean = batchnorm_running_mean[channel];
                    float var = batchnorm_running_var[channel];
                    float inv_std = rsqrtf(var + eps);
                    val = (val - mean) * inv_std * batchnorm_weight[channel] + batchnorm_bias[channel];

                    sum += val;
                }
            }
        }
    }

    output[idx] = sum / (output_depth * output_height * output_width);
}

torch::Tensor fused_conv_transpose_scale_batchnorm_avgpool3d_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor batchnorm_weight,
    torch::Tensor batchnorm_bias,
    torch::Tensor batchnorm_running_mean,
    torch::Tensor batchnorm_running_var,
    int kernel_size,
    float scale_factor,
    int conv_stride,
    int conv_pad,
    int conv_dilation
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = input_depth * conv_stride + 2 * conv_pad - conv_dilation;
    int output_height = input_height * conv_stride + 2 * conv_pad - conv_dilation;
    int output_width = input_width * conv_stride + 2 * conv_pad - conv_dilation;

    auto output = torch::empty({input_batch, conv_weight.size(0)}, input.options());

    int num_blocks = (input_batch * conv_weight.size(0) + 255) / 256;
    int threads_per_block = 256;

    fused_conv_transpose_scale_batchnorm_avgpool3d_kernel<<<num_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        conv_weight.const_data_ptr<float>(),
        conv_bias.const_data_ptr<float>(),
        batchnorm_weight.const_data_ptr<float>(),
        batchnorm_bias.const_data_ptr<float>(),
        batchnorm_running_mean.const_data_ptr<float>(),
        batchnorm_running_var.const_data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width,
        kernel_size,
        scale_factor,
        eps,
        conv_stride,
        conv_pad,
        conv_dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_scale_batchnorm_avgpool3d_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor batchnorm_weight,
    torch::Tensor batchnorm_bias,
    torch::Tensor batchnorm_running_mean,
    torch::Tensor batchnorm_running_var,
    int kernel_size,
    float scale_factor,
    int conv_stride,
    int conv_pad,
    int conv_dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_scale_batchnorm_avgpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        return fused_ops.fused_conv_transpose_scale_batchnorm_avgpool3d_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.conv_transpose.kernel_size[0],
            self.scale_factor,
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.dilation[0]
        )