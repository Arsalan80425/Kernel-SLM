import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + Tanh + Scale + Bias + MaxPool
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, const float* scaling, float* output,
                                int N, int C, int H, int W, int kernel_size, int stride, int pool_kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = N * C * (H / stride) * (W / stride);
    if (idx >= total_output_elements) return;

    // Calculate output indices
    int n = idx / (C * (H / stride) * (W / stride));
    int remaining = idx % (C * (H / stride) * (W / stride));
    int c = remaining / ((H / stride) * (W / stride));
    remaining %= (H / stride) * (W / stride);
    int h_out = remaining / (W / stride);
    int w_out = remaining % (W / stride);

    // Calculate input window
    int h_start = h_out * stride;
    int w_start = w_out * stride;

    // Convolution with tanh and scaling
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            if (h_in < H && w_in < W) {
                sum += input[((n * C + c) * H + h_in) * W + w_in] * weight[kh * kernel_size + kw];
            }
        }
    }
    float conv_out = tanhf(sum * scaling[0]);

    // Add bias
    conv_out += bias[c];

    // Max pooling
    float max_val = -INFINITY;
    for (int kh = 0; kh < pool_kernel_size; ++kh) {
        for (int kw = 0; kw < pool_kernel_size; ++kw) {
            int h_in = h_out * stride + kh;
            int w_in = w_out * stride + kw;
            if (h_in < H && w_in < W) {
                max_val = fmaxf(max_val, conv_out);
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scaling,
                             int kernel_size, int stride, int pool_kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int H_out = H / stride;
    int W_out = W / stride;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int num_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W, kernel_size, stride, pool_kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scaling,
                             int kernel_size, int stride, int pool_kernel_size);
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
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.bias,
            torch.tensor([self.scaling_factor]),
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.max_pool.kernel_size[0]
        )