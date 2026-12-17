import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output,
                              int input_channels, int out_channels, int kernel_size,
                              int stride, int padding, int batch_size, int input_h, int input_w,
                              int output_h, int output_w, int kernel_h, int kernel_w) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (index >= total_elements) return;

    int n = index / (out_channels * output_h * output_w);
    int remaining = index % (out_channels * output_h * output_w);
    int c_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= input_w) continue;
            int input_idx = n * input_channels * input_h * input_w +
                            c_in * input_h * input_w +
                            h_in * input_w +
                            w_in;
            int weight_idx = c_in * input_channels * kernel_h * kernel_w +
                             kh * kernel_w +
                             kw;
            sum += input[input_idx] * weight[weight_idx];
        }
    }
    output[index] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int out_channels = weight.size(1);

    int output_h = (input_h + 2 * padding - kernel_h) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_w) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        out_channels,
        kernel_h,
        stride,
        padding,
        batch_size,
        input_h,
        input_w,
        output_h,
        output_w,
        kernel_h,
        kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, num_classes, kernel_size=11, stride=4, padding=2)

    def forward(self, x):
        return conv2d_extension.conv2d_cuda(x, self.conv1.weight, self.conv1.stride[0], self.conv1.padding[0])