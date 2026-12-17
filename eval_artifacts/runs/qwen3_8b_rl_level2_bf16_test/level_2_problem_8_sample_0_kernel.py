import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused 3D conv, pooling, and reduction operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pool_d, int pool_h, int pool_w,
    float divisor,
    int bias_channels,
    int sum_dim,
    int output_depth, int output_height, int output_width,
    int total_output_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_output_elements) return;

    int n = idx / (output_depth * output_height * output_width * bias_channels);
    int c = (idx / (output_depth * output_height * output_width)) % bias_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input window start coordinates
    int start_d = d * stride_d;
    int start_h = h * stride_h;
    int start_w = w * stride_w;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_d = start_d + kd;
                int input_h = start_h + kh;
                int input_w = start_w + kw;

                if (input_d < 0 || input_d >= input_depth || input_h < 0 || input_h >= input_height || input_w < 0 || input_w >= input_width) {
                    continue;
                }

                int input_idx = n * in_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;
                float val = input[input_idx] / divisor;

                max_val = fmaxf(max_val, val);
            }
        }
    }

    // Apply max pooling and add bias
    float sum_val = 0.0f;
    for (int kd = 0; kd < pool_d; ++kd) {
        for (int kh = 0; kh < pool_h; ++kh) {
            for (int kw = 0; kw < pool_w; ++kw) {
                int input_d = start_d + kd;
                int input_h = start_h + kh;
                int input_w = start_w + kw;

                if (input_d < 0 || input_d >= input_depth || input_h < 0 || input_h >= input_height || input_w < 0 || input_w >= input_width) {
                    continue;
                }

                int input_idx = n * in_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;
                float val = input[input_idx] / divisor;

                sum_val += val;
            }
        }
    }

    sum_val += (c < bias_channels) ? (float)bias[c] : 0.0f;

    // Apply sum reduction
    float sum = sum_val;
    for (int s = sum_dim / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            sum += __shfl_down_sync(0xffffffff, sum, s);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[idx] = sum;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pool_d, int pool_h, int pool_w,
    float divisor,
    int bias_channels,
    int sum_dim
) {
    // Calculate output dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - kernel_d) / stride_d + 1;
    int output_height = (input_height - kernel_h) / stride_h + 1;
    int output_width = (input_width - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, bias_channels, output_depth, output_height, output_width}, input.options());

    int total_output_elements = output.numel();

    int block_size = 256;
    int grid_size = (total_output_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        input_depth,
        input_height,
        input_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pool_d, pool_h, pool_w,
        divisor,
        bias_channels,
        sum_dim,
        output_depth, output_height, output_width,
        total_output_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pool_d, int pool_h, int pool_w,
    float divisor,
    int bias_channels,
    int sum_dim
);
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
        kernel_d, kernel_h, kernel_w = self.conv.kernel_size
        stride_d, stride_h, stride_w = self.conv.stride
        pool_d, pool_h, pool_w = self.max_pool.kernel_size
        return fused_ops.fused_ops_cuda(
            x,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            pool_d, pool_h, pool_w,
            self.divisor,
            self.bias.shape[0],
            self.sum_dim
        )