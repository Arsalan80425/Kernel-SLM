import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + pooling with element-wise ops
source = """
#include <torch/extension.h>

__global__ void fused_conv_pool_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int H_in, int W_in,
    int kernel_size, int stride, int padding, int dilation,
    int kernel_size_pool, int stride_pool, int padding_pool,
    float subtract1, float subtract2, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in = c_out * kernel_size * kernel_size;
    int h_start = h_out * stride_pool - padding_pool;
    int w_start = w_out * stride_pool - padding_pool;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh * dilation;
            int w_in = w_start + kw * dilation;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in +
                                c_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    sum /= (kernel_size * kernel_size);

    float val = (sum - subtract1) * (1.0f - tanhf(sum - subtract1)) - subtract2;

    int output_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = val;
}

torch::Tensor fused_conv_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    int kernel_size_pool, int stride_pool, int padding_pool,
    float subtract1, float subtract2
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int H_pool_out = (H_out + 2 * padding_pool - kernel_size_pool) / stride_pool + 1;
    int W_pool_out = (W_out + 2 * padding_pool - kernel_size_pool) / stride_pool + 1;

    auto output = torch::empty({N, C_out, H_pool_out, W_pool_out}, input.options());

    int num_elements = N * C_out * H_pool_out * W_pool_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_size, stride, padding, dilation,
        kernel_size_pool, stride_pool, padding_pool,
        subtract1, subtract2, H_pool_out, W_pool_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    int kernel_size_pool, int stride_pool, int padding_pool,
    float subtract1, float subtract2
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_pool_cuda'],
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
        return fused_ops.fused_conv_pool_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0], self.conv.dilation[0],
            self.avgpool.kernel_size[0], self.avgpool.stride[0], self.avgpool.padding[0],
            self.subtract1_value, self.subtract2_value
        )