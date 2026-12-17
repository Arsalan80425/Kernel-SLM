import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, tanh, and average pooling
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_conv_sub_tanh_sub_avgpool_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int H, int W,
    int kernel_size, int stride, int padding, int dilation,
    int out_channels, float subtract1, float subtract2,
    int kernel_size_pool, int stride_pool, int padding_pool
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * out_channels * (H / stride_pool) * (W / stride_pool);
    if (idx >= total_elements) return;

    int n = idx / (out_channels * (H / stride_pool) * (W / stride_pool));
    int remaining = idx % (out_channels * (H / stride_pool) * (W / stride_pool));
    int c_out = remaining / ((H / stride_pool) * (W / stride_pool));
    remaining %= (H / stride_pool) * (W / stride_pool);
    int h_out = remaining / (W / stride_pool);
    int w_out = remaining % (W / stride_pool);

    int h_start = h_out * stride_pool - padding_pool;
    int w_start = w_out * stride_pool - padding_pool;

    float sum = 0.0f;

    for (int c_in = 0; c_in < C; ++c_in) {
        for (int kh = 0; kh < kernel_size_pool; ++kh) {
            for (int kw = 0; kw < kernel_size_pool; ++kw) {
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int input_idx = n * C * H * W + c_in * H * W + h_in * W + w_in;
                    float val = input[input_idx];
                    val = val - subtract1;
                    val = tanhf(val);
                    val = val - subtract2;
                    val *= weight[c_in * out_channels + c_out];
                    val += bias[c_out];
                    sum += val;
                }
            }
        }
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.x == 0) {
        int output_idx = n * out_channels * (H / stride_pool) * (W / stride_pool) + c_out * (H / stride_pool) * (W / stride_pool) + h_out * (W / stride_pool) + w_out;
        output[output_idx] = sum / (kernel_size_pool * kernel_size_pool);
    }
}

torch::Tensor fused_conv_sub_tanh_sub_avgpool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    int kernel_size_pool, int stride_pool, int padding_pool
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int out_channels = weight.size(0);
    int H_out = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    H_out /= stride_pool;
    W_out /= stride_pool;

    auto output = torch::empty({N, out_channels, H_out, W_out}, input.options());

    int total_elements = N * out_channels * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_sub_tanh_sub_avgpool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding, dilation,
        out_channels, subtract1_value, subtract2_value,
        kernel_size_pool, stride_pool, padding_pool
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_sub_tanh_sub_avgpool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    int kernel_size_pool, int stride_pool, int padding_pool
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_sub_tanh_sub_avgpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        return fused_ops.fused_conv_sub_tanh_sub_avgpool_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0], self.conv.dilation[0],
            self.avgpool.kernel_size[0], self.avgpool.stride[0], self.avgpool.padding[0]
        )