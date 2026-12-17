import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, HardSwish, MaxPool, and Mish
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float subtract_value,
    float* output,
    int kernel_size,
    int input_h, int input_w,
    int out_h, int out_w,
    int stride_h, int stride_w,
    int weight_h, int weight_w,
    int in_channels, int out_channels,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * out_h * out_w) return;

    int n = idx / (out_channels * out_h * out_w);
    int remaining = idx % (out_channels * out_h * out_w);
    int c = remaining / (out_h * out_w);
    remaining %= (out_h * out_w);
    int h = remaining / out_w;
    int w = remaining % out_w;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int input_h_start = h * stride_h - i;
        if (input_h_start < 0) continue;
        for (int j = 0; j < kernel_size; ++j) {
            int input_w_start = w * stride_w - j;
            if (input_w_start < 0) continue;
            sum += input[n * in_channels * input_h * input_w + c * input_h * input_w + input_h_start * input_w + input_w_start];
        }
    }

    sum = sum * (1.0f / kernel_size) + bias[c];

    float hardswish = sum * (sum > 0.0f) * (sum < 6.0f) * (sum + 3.0f) / 6.0f;
    hardswish -= subtract_value;

    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        int h_start = h * stride_h - i;
        if (h_start < 0) continue;
        for (int j = 0; j < kernel_size; ++j) {
            int w_start = w * stride_w - j;
            if (w_start < 0) continue;
            float val = hardswish;
            if (val > max_val) max_val = val;
        }
    }

    float mish = max_val * tanhf(fmaf(max_val, 0.0f, 1.0f) / (1.0f + expf(-max_val)));

    int output_idx = n * out_channels * out_h * out_w + c * out_h * out_w + h * out_w + w;
    output[output_idx] = mish;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value,
    int kernel_size,
    int stride_h,
    int stride_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int out_channels = weight.size(0);
    int weight_h = weight.size(2);
    int weight_w = weight.size(3);

    int out_h = (input_h - weight_h) / stride_h + 1;
    int out_w = (input_w - weight_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, out_h, out_w}, input.options());

    int total_elements = batch_size * out_channels * out_h * out_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        subtract_value,
        output.mutable_data_ptr<float>(),
        kernel_size,
        input_h, input_w,
        out_h, out_w,
        stride_h, stride_w,
        weight_h, weight_w,
        in_channels, out_channels,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value, int kernel_size, int stride_h, int stride_w);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        return fused_ops.fused_ops_cuda(x, self.conv.weight, self.conv.bias, self.subtract_value, kernel_size, stride_h, stride_w)