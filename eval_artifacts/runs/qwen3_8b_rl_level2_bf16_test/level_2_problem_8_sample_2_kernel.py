import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for convolution, pooling, bias, and sum
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* bias, float* output,
                             int batch_size, int out_channels, int input_depth, int input_height, int input_width,
                             int pool_kernel_d, int pool_kernel_h, int pool_kernel_w,
                             int pool_stride_d, int pool_stride_h, int pool_stride_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c = idx % out_channels;

    int d_start = (b * pool_kernel_d) / pool_stride_d;
    int h_start = (c * pool_kernel_h) / pool_stride_h;
    int w_start = (c * pool_kernel_w) / pool_stride_w;

    float max_val = -INFINITY;
    for (int dd = d_start; dd < d_start + pool_kernel_d; ++dd) {
        for (int hh = h_start; hh < h_start + pool_kernel_h; ++hh) {
            for (int ww = w_start; ww < w_start + pool_kernel_w; ++ww) {
                int input_idx = b * out_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                dd * input_height * input_width +
                                hh * input_width +
                                ww;
                if (dd < input_depth && hh < input_height && ww < input_width) {
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    output[idx] = max_val + bias[c];
}

torch::Tensor fused_op(torch::Tensor input, torch::Tensor bias,
                       int pool_kernel_d, int pool_kernel_h, int pool_kernel_w,
                       int pool_stride_d, int pool_stride_h, int pool_stride_w) {
    int batch_size = input.size(0);
    int out_channels = bias.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    auto output = torch::zeros({batch_size, out_channels}, input.options());

    int num_elements = batch_size * out_channels;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, out_channels,
        input_depth, input_height, input_width,
        pool_kernel_d, pool_kernel_h, pool_kernel_w,
        pool_stride_d, pool_stride_h, pool_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, torch::Tensor bias,
                       int pool_kernel_d, int pool_kernel_h, int pool_kernel_w,
                       int pool_stride_d, int pool_stride_h, int pool_stride_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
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
        x = self.conv(x)
        x = x / self.divisor
        x = self.max_pool(x)
        x = self.global_avg_pool(x)
        x = fused_ops.fused_op(x, self.bias, 
                               self.max_pool.kernel_size[0], self.max_pool.kernel_size[1], self.max_pool.kernel_size[2],
                               self.max_pool.stride[0], self.max_pool.stride[1], self.max_pool.stride[2])
        return x.sum(dim=self.sum_dim)