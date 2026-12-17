import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, division, max pooling, global average pooling, bias addition, and sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_div_max_pool_avg_add_sum_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float divisor,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pool_d, int pool_h, int pool_w,
    int input_d_stride, int input_h_stride, int input_w_stride,
    int output_d_stride, int output_h_stride, int output_w_stride,
    float* output,
    int sum_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch) return;

    // Compute input window for convolution
    int d_start = (idx / (input_width * output_width)) % input_depth;
    int h_start = (idx / output_width) % input_height;
    int w_start = idx % input_width;

    float max_val = -INFINITY;
    for (int d = d_start; d < d_start + kernel_d; d++) {
        for (int h = h_start; h < h_start + kernel_h; h++) {
            for (int w = w_start; w < w_start + kernel_w; w++) {
                int input_idx = idx * input_depth * input_height * input_width + 
                                d * input_height * input_width + 
                                h * input_width + 
                                w;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    float avg_val = max_val / divisor;
    avg_val += bias[idx % output_channels];
    output[idx] = avg_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor, 
                             int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, 
                             int pool_d, int pool_h, int pool_w, int sum_dim) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_channels = weight.size(0);
    int output_depth = input_depth / pool_d;
    int output_height = input_height / pool_h;
    int output_width = input_width / pool_w;

    auto output = torch::empty({input_batch, output_channels}, input.options());
    int total_elements = input_batch * output_channels;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_div_max_pool_avg_add_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        divisor,
        input_batch, input_channels, input_depth, input_height, input_width,
        output_channels, output_depth, output_height, output_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pool_d, pool_h, pool_w,
        input.stride(2), input.stride(3), input.stride(4),
        output.stride(1), output.stride(2), output.stride(3),
        output.data_ptr<float>(),
        sum_dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor, 
                             int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, 
                             int pool_d, int pool_h, int pool_w, int sum_dim);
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
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.divisor,
            self.conv.kernel_size[0], self.conv.kernel_size[1], self.conv.kernel_size[2],
            self.conv.stride[0], self.conv.stride[1], self.conv.stride[2],
            self.max_pool.kernel_size[0], self.max_pool.kernel_size[1], self.max_pool.kernel_size[2],
            self.sum_dim
        )