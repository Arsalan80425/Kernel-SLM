import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, element-wise operations, and average pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_ops_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int stride_h, int stride_w, int kernel_h, int kernel_w,
    int input_h, int input_w, int output_h, int output_w,
    int channels, int kernel_size, float subtract1, float tanh_scale,
    float subtract2, float pool_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_h * output_w) return;

    int h_out = idx / output_w;
    int w_out = idx % output_w;

    int start_h = h_out * stride_h;
    int start_w = w_out * stride_w;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int h_in = start_h + i;
        if (h_in >= input_h) break;
        for (int j = 0; j < kernel_size; ++j) {
            int w_in = start_w + j;
            if (w_in >= input_w) break;
            int input_idx = ((h_in * input_w + w_in) * channels) + blockIdx.y;
            sum += input[input_idx];
        }
    }

    float avg = sum / (kernel_size * kernel_size);
    avg = tanh(avg * tanh_scale);
    avg = avg - subtract2;

    int output_idx = (h_out * output_w + w_out) * channels + blockIdx.y;
    output[output_idx] = avg;
}

torch::Tensor fused_conv_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride_h, int stride_w, int kernel_h, int kernel_w,
    int input_h, int input_w, int output_h, int output_w,
    int channels, int kernel_size, float subtract1, float tanh_scale,
    float subtract2, float pool_size) {

    auto output = torch::empty({output_h, output_w, channels}, input.options());

    int block_size = 256;
    int num_blocks = (output_h * output_w + block_size - 1) / block_size;

    fused_conv_ops_kernel<<<num_blocks, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        stride_h, stride_w, kernel_h, kernel_w,
        input_h, input_w, output_h, output_w,
        channels, kernel_size, subtract1, tanh_scale,
        subtract2, pool_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride_h, int stride_w, int kernel_h, int kernel_w,
    int input_h, int input_w, int output_h, int output_w,
    int channels, int kernel_size, float subtract1, float tanh_scale,
    float subtract2, float pool_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        kernel_size = self.avgpool.kernel_size[0]
        stride_h = self.avgpool.stride[0]
        stride_w = self.avgpool.stride[1]
        input_h, input_w = x.size(2), x.size(3)
        output_h, output_w = self.avgpool.output_size[0], self.avgpool.output_size[1]
        channels = self.conv.out_channels
        tanh_scale = 1.0 / self.avgpool.kernel_size[0]

        return fused_ops.fused_conv_ops_cuda(
            x, self.conv.weight, self.conv.bias,
            stride_h, stride_w, kernel_size, kernel_size,
            input_h, input_w, output_h, output_w,
            channels, kernel_size, self.subtract1_value, tanh_scale,
            self.subtract2_value, self.avgpool.kernel_size[0]
        )