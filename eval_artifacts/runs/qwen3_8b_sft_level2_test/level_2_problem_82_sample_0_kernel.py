import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, tanh, scaling, bias, and max pooling
source = """
#include <torch/extension.h>

__global__ void conv_tanh_scale_bias_pool_kernel(
    const float* input, const float* weight, const float* bias, float scaling_factor,
    float* output, int batch_size, int in_channels, int out_channels, int H_in, int W_in,
    int kernel_size, int stride, int padding, int H_out, int W_out, int pool_kernel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    int n = idx / (out_channels * H_out * W_out);
    int remaining = idx % (out_channels * H_out * W_out);
    int c = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    float sum = 0.0f;
    for (int i = -kernel_size/2; i <= kernel_size/2; ++i) {
        for (int j = -kernel_size/2; j <= kernel_size/2; ++j) {
            int h_in = h_out * stride + i;
            int w_in = w_out * stride + j;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * in_channels * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[c * in_channels * kernel_size * kernel_size + (i + kernel_size/2) * kernel_size + (j + kernel_size/2)];
            }
        }
    }
    float conv_out = tanhf(sum * scaling_factor) + bias[c];

    int pool_start_h = h_out * pool_kernel_size;
    int pool_start_w = w_out * pool_kernel_size;
    float max_val = -INFINITY;
    for (int ph = 0; ph < pool_kernel_size; ++ph) {
        for (int pw = 0; pw < pool_kernel_size; ++pw) {
            int pool_h = pool_start_h + ph;
            int pool_w = pool_start_w + pw;
            int output_idx = n * out_channels * H_out * W_out + c * H_out * W_out + pool_h * W_out + pool_w;
            output[output_idx] = conv_out;
            max_val = fmaxf(max_val, conv_out);
        }
    }
    output[idx] = max_val;
}

torch::Tensor conv_tanh_scale_bias_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor,
    int kernel_size, int stride, int padding, int pool_kernel_size
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int out_channels = weight.size(0);
    int H_out = (H_in - kernel_size + 2 * padding) / stride + 1;
    int W_out = (W_in - kernel_size + 2 * padding) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_tanh_scale_bias_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels, H_in, W_in,
        kernel_size, stride, padding, H_out, W_out, pool_kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_tanh_scale_bias_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor,
    int kernel_size, int stride, int padding, int pool_kernel_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_tanh_scale_bias_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.conv_tanh_scale_bias_pool_cuda(
            x, self.conv.weight, self.bias, self.scaling_factor,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0],
            self.max_pool.kernel_size[0]
        )