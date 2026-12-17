import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv + Multiply + LeakyReLU + GELU
source = """
#include <torch/extension.h>

__global__ void conv_leaky_gelu_kernel(
    const float* input, const float* weight, const float* bias, const float* multiplier,
    float* output, int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int weight_stride_c, int weight_stride_h, int weight_stride_w,
    int bias_stride_c,
    int multiplier_shape_n, int multiplier_shape_c, int multiplier_shape_h, int multiplier_shape_w,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w,
    int output_h, int output_w, int channels, int input_h, int input_w, int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * output_h * output_w) return;

    int n = idx / (channels * output_h * output_w);
    int remaining = idx % (channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int oh = remaining / output_w;
    int ow = remaining % output_w;

    int start_h = oh * stride_h - padding_h;
    int start_w = ow * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int ih = start_h + kh;
        if (ih < 0 || ih >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int iw = start_w + kw;
            if (iw < 0 || iw >= input_w) continue;
            int input_idx = n * input_stride_n + c * input_stride_c + ih * input_stride_h + iw * input_stride_w;
            sum += input[input_idx] * weight[c * weight_stride_c + kh * weight_stride_h + kw * weight_stride_w];
        }
    }
    sum += bias[c * bias_stride_c];

    float multiplier_val = multiplier[c * multiplier_shape_c];
    float x = sum * multiplier_val;

    float leaky_relu = (x > 0) ? x : 0.01f * x;
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));

    output[idx] = leaky_relu * gelu;
}

torch::Tensor conv_leaky_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor multiplier,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w
) {
    int batch_size = input.size(0);
    int channels = weight.size(0);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, channels, output_h, output_w}, input.options());

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int weight_stride_c = weight.stride(0);
    int weight_stride_h = weight.stride(2);
    int weight_stride_w = weight.stride(3);

    int bias_stride_c = bias.stride(0);

    int multiplier_shape_n = multiplier.size(0);
    int multiplier_shape_c = multiplier.size(1);
    int multiplier_shape_h = multiplier.size(2);
    int multiplier_shape_w = multiplier.size(3);

    int total_elements = batch_size * channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_leaky_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), multiplier.data_ptr<float>(),
        output.data_ptr<float>(), input_stride_n, input_stride_c, input_stride_h, input_stride_w,
        weight_stride_c, weight_stride_h, weight_stride_w,
        bias_stride_c,
        multiplier_shape_n, multiplier_shape_c, multiplier_shape_h, multiplier_shape_w,
        kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
        output_h, output_w, channels, input_h, input_w, batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_leaky_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor multiplier,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_leaky_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        padding_h, padding_w = self.conv.padding
        return fused_ops.conv_leaky_gelu_cuda(
            x, self.conv.weight, self.conv.bias, self.multiplier,
            kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w
        )