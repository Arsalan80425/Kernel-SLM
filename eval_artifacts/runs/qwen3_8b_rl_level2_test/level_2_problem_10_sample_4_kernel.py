import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* maxpool_input,
    const float* maxpool_weight,
    const float* maxpool_bias,
    float hardtanh_min,
    float hardtanh_max,
    float* output,
    int batch_size,
    int in_channels,
    int height,
    int width,
    int kernel_size,
    int stride,
    int padding,
    int maxpool_kernel,
    int maxpool_stride,
    int H_out,
    int W_out,
    int maxpool_H_out,
    int maxpool_W_out,
    int total_output_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_output_elements) return;

    int b = idx / (in_channels * H_out * W_out);
    int remaining = idx % (in_channels * H_out * W_out);
    int c = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // ConvTranspose
    int h_in = (h_out - 1) * stride - 2 * padding;
    int w_in = (w_out - 1) * stride - 2 * padding;
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in_start = h_in + kh;
        if (h_in_start < 0) h_in_start = 0;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in_start = w_in + kw;
            if (w_in_start < 0) w_in_start = 0;
            int input_idx = b * in_channels * height * width + c * height * width + h_in_start * width + w_in_start;
            sum += input[input_idx] * weight[c * kernel_size * kernel_size + kh * kernel_size + kw];
        }
    }
    sum += bias[c];
    output[idx] = sum;

    // MaxPool
    int maxpool_start_h = h_out * maxpool_stride;
    int maxpool_start_w = w_out * maxpool_stride;
    float max_val = -INFINITY;
    for (int i = 0; i < maxpool_kernel; ++i) {
        int h = maxpool_start_h + i;
        if (h >= maxpool_H_out) break;
        for (int j = 0; j < maxpool_kernel; ++j) {
            int w = maxpool_start_w + j;
            if (w >= maxpool_W_out) break;
            int input_idx = b * out_channels * maxpool_H_out * maxpool_W_out + c * maxpool_H_out * maxpool_W_out + h * maxpool_W_out + w;
            max_val = fmaxf(max_val, output[input_idx]);
        }
    }
    output[idx] = max_val;

    // Hardtanh
    output[idx] = fminf(fmaxf(output[idx], hardtanh_min), hardtanh_max);

    // Mean
    float mean = 0.0f;
    for (int i = 0; i < maxpool_kernel; ++i) {
        int h = maxpool_start_h + i;
        if (h >= maxpool_H_out) break;
        for (int j = 0; j < maxpool_kernel; ++j) {
            int w = maxpool_start_w + j;
            if (w >= maxpool_W_out) break;
            int input_idx = b * out_channels * maxpool_H_out * maxpool_W_out + c * maxpool_H_out * maxpool_W_out + h * maxpool_W_out + w;
            mean += output[input_idx];
        }
    }
    mean /= (maxpool_kernel * maxpool_kernel);
    output[idx] = mean;

    // Tanh
    output[idx] = tanhf(output[idx]);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                            torch::Tensor maxpool_input, torch::Tensor maxpool_weight, torch::Tensor maxpool_bias,
                            float hardtanh_min, float hardtanh_max) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int kernel_size = weight.size(2);
    int stride = weight.size(3);
    int padding = weight.size(4);

    int H_out = ((height - 1) * stride + 2 * padding - kernel_size) / stride + 1;
    int W_out = ((width - 1) * stride + 2 * padding - kernel_size) / stride + 1;

    int maxpool_kernel = maxpool_input.size(2);
    int maxpool_stride = maxpool_input.size(3);
    int maxpool_H_out = maxpool_input.size(2);
    int maxpool_W_out = maxpool_input.size(3);

    int total_output_elements = batch_size * in_channels * H_out * W_out;
    torch::Tensor output = torch::empty({batch_size, in_channels, H_out, W_out}, input.options());

    int block_size = 256;
    int grid_size = (total_output_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        maxpool_input.data_ptr<float>(),
        maxpool_weight.data_ptr<float>(),
        maxpool_bias.data_ptr<float>(),
        hardtanh_min,
        hardtanh_max,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        height,
        width,
        kernel_size,
        stride,
        padding,
        maxpool_kernel,
        maxpool_stride,
        H_out,
        W_out,
        maxpool_H_out,
        maxpool_W_out,
        total_output_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                            torch::Tensor maxpool_input, torch::Tensor maxpool_weight, torch::Tensor maxpool_bias,
                            float hardtanh_min, float hardtanh_max);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        maxpool_weight = self.maxpool.weight
        maxpool_bias = self.maxpool.bias
        return fused_ops.fused_ops_cuda(x, weight, bias, x, maxpool_weight, maxpool_bias, self.hardtanh.min_val, self.hardtanh.max_val)