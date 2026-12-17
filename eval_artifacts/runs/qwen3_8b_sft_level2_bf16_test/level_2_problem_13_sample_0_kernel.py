import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d + MeanPool + Bias + Softmax + Tanh + Scale
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

__global__ void fused_ops_kernel(
    const float* input, int input_stride_b, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    const float* weight, int weight_stride_c_in, int weight_stride_d, int weight_stride_h, int weight_stride_w,
    float* output, int output_stride_n, int output_stride_c, int output_stride_d, int output_stride_h, int output_stride_w,
    int batch_size, int in_channels, int out_channels, int input_depth, int input_height, int input_width,
    int kernel_size, int stride, int padding, float scaling_factor, int output_depth, int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_depth * output_height * output_width;
    if (idx >= total_elements) return;

    // Decompose idx into n, c, d, h, w
    int n = idx / (out_channels * output_depth * output_height * output_width);
    int rem = idx % (out_channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h = rem / output_width;
    int w = rem % output_width;

    // Compute conv transpose output element
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int id = d * stride + kd - padding;
        if (id < 0 || id >= input_depth) continue;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int ih = h * stride + kh - padding;
            if (ih < 0 || ih >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int iw = w * stride + kw - padding;
                if (iw < 0 || iw >= input_width) continue;
                int input_idx = n * input_stride_b + c * input_stride_c + id * input_stride_d + ih * input_stride_h + iw * input_stride_w;
                sum += input[input_idx] * weight[c * weight_stride_c_in + kd * weight_stride_d + kh * weight_stride_h + kw * weight_stride_w];
            }
        }
    }

    // Mean pooling
    float mean = sum / kernel_size;

    // Bias add
    mean += 1.0f;

    // Softmax
    float max_val = -INFINITY;
    float sum_exp = 0.0f;
    for (int c2 = 0; c2 < out_channels; ++c2) {
        int idx2 = n * output_stride_n + c2 * output_stride_c + d * output_stride_d + h * output_stride_h + w * output_stride_w;
        float val = mean + 1.0f;
        max_val = fmaxf(max_val, val);
        sum_exp += expf(val - max_val);
    }

    float softmax = expf((mean + 1.0f) - max_val) / sum_exp;

    // Tanh and scale
    output[idx] = tanhf(softmax) * scaling_factor;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor,
    int kernel_size, int stride, int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int out_channels = weight.size(0);
    int weight_depth = weight.size(2);
    int weight_height = weight.size(3);
    int weight_width = weight.size(4);

    int output_depth = (input_depth - 1) * stride + kernel_size - 2 * padding;
    int output_height = (input_height - 1) * stride + kernel_size - 2 * padding;
    int output_width = (input_width - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    fused_ops_kernel<<<
        (batch_size * out_channels * output_depth * output_height * output_width + 255) / 256,
        256
    >>>(
        input.const_data_ptr<float>(),
        input.stride(0), input.stride(1), input.stride(2), input.stride(3), input.stride(4),
        weight.const_data_ptr<float>(),
        weight.stride(0), weight.stride(2), weight.stride(3), weight.stride(4),
        output.mutable_data_ptr<float>(),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3), output.stride(4),
        batch_size, in_channels, out_channels, input_depth, input_height, input_width,
        kernel_size, stride, padding, scaling_factor,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor,
                             int kernel_size, int stride, int padding);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, self.conv_transpose.weight, self.bias, self.scaling_factor,
            self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0]
        )