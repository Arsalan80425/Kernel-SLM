import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Mish + Hardtanh + Scale
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void conv_transpose_mish_hardtanh_scale_kernel(
    const float* input,
    float* output,
    const float* conv_weights,
    const float* conv_bias,
    int input_batch, int input_channels, int input_height, int input_width,
    int output_batch, int output_channels, int output_height, int output_width,
    int kernel_size, int stride, int padding, int output_padding,
    float add_value, float scale,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int batch = idx / (output_channels * output_height * output_width);
    int remaining = idx % (output_channels * output_height * output_width);
    int channel = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int out_h = remaining / output_width;
    int out_w = remaining % output_width;

    // Calculate input indices
    int in_h_start = out_h * stride - padding - output_padding;
    int in_w_start = out_w * stride - padding - output_padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int in_h = in_h_start + kh;
            int in_w = in_w_start + kw;
            if (in_h >= 0 && in_h < input_height && in_w >= 0 && in_w < input_width) {
                int input_idx = batch * input_channels * input_height * input_width +
                                channel * input_height * input_width +
                                in_h * input_width +
                                in_w;
                sum += input[input_idx] * conv_weights[kh * kernel_size + kw];
            }
        }
    }

    sum += conv_bias[channel];
    float tanh_val = tanhf(sum);
    float mish = sum * tanh_val * (1.0f + tanhf(0.5f * sum));
    float scaled = (mish + add_value) * scale;

    int output_idx = batch * output_channels * output_height * output_width +
                     channel * output_height * output_width +
                     out_h * output_width +
                     out_w;
    output[output_idx] = fminf(fmaxf(scaled, -1.0f), 1.0f);
}

torch::Tensor conv_transpose_mish_hardtanh_scale_cuda(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor conv_bias,
    int input_batch, int input_channels, int input_height, int input_width,
    int output_batch, int output_channels, int output_height, int output_width,
    int kernel_size, int stride, int padding, int output_padding,
    float add_value, float scale
) {
    int total_elements = output_batch * output_channels * output_height * output_width;
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    conv_transpose_mish_hardtanh_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        conv_weights.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        input_batch, input_channels, input_height, input_width,
        output_batch, output_channels, output_height, output_width,
        kernel_size, stride, padding, output_padding,
        add_value, scale,
        total_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_mish_hardtanh_scale_cuda(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor conv_bias,
    int input_batch, int input_channels, int input_height, int input_width,
    int output_batch, int output_channels, int output_height, int output_width,
    int kernel_size, int stride, int padding, int output_padding,
    float add_value, float scale
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_mish_hardtanh_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        return conv_ext.conv_transpose_mish_hardtanh_scale_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            x.size(0),
            self.conv_transpose.in_channels,
            x.size(2),
            x.size(3),
            self.conv_transpose.out_channels,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.add_value,
            self.scale
        )