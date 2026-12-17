import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>

// Fused ConvTranspose + MaxPool + Hardtanh kernel
__global__ void conv_transpose_maxpool_hardtanh_kernel(
    const float* input, float* output,
    int input_batch, int input_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    int maxpool_kernel, int maxpool_stride,
    float hardtanh_min, float hardtanh_max,
    int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * input_channels * output_height * output_width) return;

    int b = idx / (input_channels * output_height * output_width);
    int c = (idx / (output_height * output_width)) % input_channels;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // ConvTranspose calculation
    int input_h = (h - 1) * stride + kernel_size - 2 * padding;
    int input_w = (w - 1) * stride + kernel_size - 2 * padding;

    float val = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int input_hh = input_h - kh;
        if (input_hh < 0 || input_hh >= input_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_ww = input_w - kw;
            if (input_ww < 0 || input_ww >= input_width) continue;
            val += input[b * input_channels * input_height * input_width 
                       + c * input_height * input_width 
                       + input_hh * input_width + input_ww];
        }
    }
    val /= (kernel_size * kernel_size);

    // MaxPool
    int start_h = h * maxpool_stride;
    int start_w = w * maxpool_stride;
    float max_val = -INFINITY;
    for (int i = 0; i < maxpool_kernel; ++i) {
        int h1 = start_h + i;
        if (h1 >= output_height) break;
        for (int j = 0; j < maxpool_kernel; ++j) {
            int w1 = start_w + j;
            if (w1 >= output_width) break;
            int input_hh = h1 * stride + kernel_size - 2 * padding;
            int input_ww = w1 * stride + kernel_size - 2 * padding;
            if (input_hh < 0 || input_hh >= input_height || input_ww < 0 || input_ww >= input_width) continue;
            max_val = fmaxf(max_val, val);
        }
    }

    // Hardtanh
    max_val = fmaxf(fminf(max_val, hardtanh_max), hardtanh_min);

    output[b * input_channels * output_height * output_width 
         + c * output_height * output_width 
         + h * output_width + w] = max_val;
}

// Fused Mean + Tanh kernel
__global__ void mean_tanh_kernel(
    const float* input, float* output,
    int batch_size, int channels, int height, int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels) return;

    int b = idx / channels;
    int c = idx % channels;

    float sum = 0.0f;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            sum += input[b * channels * height * width 
                       + c * height * width 
                       + i * width + j];
        }
    }
    float mean = sum / (height * width);
    output[b * channels + c] = tanhf(mean);
}

torch::Tensor conv_transpose_maxpool_hardtanh_cuda(
    torch::Tensor input, int kernel_size, int stride, int padding,
    int maxpool_kernel, int maxpool_stride, float hardtanh_min, float hardtanh_max
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_height = ((input_height - 1) * stride + kernel_size - 2 * padding + 1) / stride;
    int output_width = ((input_width - 1) * stride + kernel_size - 2 * padding + 1) / stride;

    auto output = torch::empty({input_batch, input_channels, output_height, output_width}, input.options());

    int total_elements = input_batch * input_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_maxpool_hardtanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        input_batch, input_channels,
        input_height, input_width,
        kernel_size, stride, padding,
        maxpool_kernel, maxpool_stride,
        hardtanh_min, hardtanh_max,
        output_height, output_width
    );

    return output;
}

torch::Tensor mean_tanh_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int channels = input.size(1);

    auto output = torch::empty({batch_size, channels}, input.options());

    int total_elements = batch_size * channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    mean_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, channels, input.size(2), input.size(3)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_maxpool_hardtanh_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
    int maxpool_kernel, int maxpool_stride, float hardtanh_min, float hardtanh_max);
torch::Tensor mean_tanh_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_maxpool_hardtanh_cuda', 'mean_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        x = fused_ops.conv_transpose_maxpool_hardtanh_cuda(
            x, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0],
            self.maxpool.kernel_size[0], self.maxpool.stride[0], self.hardtanh.min_val, self.hardtanh.max_val
        )
        x = fused_ops.mean_tanh_cuda(x)
        return x