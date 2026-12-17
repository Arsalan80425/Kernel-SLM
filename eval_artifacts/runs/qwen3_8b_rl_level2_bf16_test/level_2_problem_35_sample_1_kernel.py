import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, int N, int C, int H, int W, 
                                 int kernel_h, int kernel_w, int stride_h, int stride_w, 
                                 int out_h, int out_w, float subtract_value, 
                                 const float* weight, int weight_stride, const float* bias, 
                                 int bias_stride, int kernel_size_h, int kernel_size_w,
                                 int pool_kernel_h, int pool_kernel_w, int pool_stride_h, 
                                 int pool_stride_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * out_h * out_w) return;

    int n = idx / (C * out_h * out_w);
    int remainder = idx % (C * out_h * out_w);
    int c = remainder / (out_h * out_w);
    remainder %= (out_h * out_w);
    int h_out = remainder / out_w;
    int w_out = remainder % out_w;

    int h_in_start = h_out * pool_stride_h;
    int w_in_start = w_out * pool_stride_w;

    float max_val = -INFINITY;
    for (int h_pool = 0; h_pool < pool_kernel_h; ++h_pool) {
        int h_in = h_in_start + h_pool;
        if (h_in >= H) continue;
        for (int w_pool = 0; w_pool < pool_kernel_w; ++w_pool) {
            int w_in = w_in_start + w_pool;
            if (w_in >= W) continue;
            int input_idx = n * C * H * W + c * H * W + h_in * W + w_in;
            float val = input[input_idx];
            val = val * weight[c * weight_stride + h_in * kernel_h * kernel_w + w_in * kernel_w];
            val += bias[c * bias_stride];
            val -= subtract_value;
            val = fmaxf(val, 0.0f) * fminf(1.0f, val / 6.0f + 0.5f);
            max_val = fmaxf(max_val, val);
        }
    }

    output[idx] = max_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             int kernel_size_h, int kernel_size_w, int stride_h, int stride_w,
                             int pool_kernel_h, int pool_kernel_w, int pool_stride_h, int pool_stride_w) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int out_h = (H - pool_kernel_h) / pool_stride_h + 1;
    int out_w = (W - pool_kernel_w) / pool_stride_w + 1;

    auto output = torch::empty({N, C, out_h, out_w}, input.options());

    int num_blocks = (N * C * out_h * out_w + 255) / 256;
    fused_ops_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size_h, kernel_size_w,
        stride_h, stride_w,
        out_h, out_w,
        subtract_value,
        weight.const_data_ptr<float>(),
        weight.stride(0),
        bias.const_data_ptr<float>(),
        bias.stride(0),
        kernel_size_h,
        kernel_size_w,
        pool_kernel_h,
        pool_kernel_w,
        pool_stride_h,
        pool_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             int kernel_size_h, int kernel_size_w, int stride_h, int stride_w,
                             int pool_kernel_h, int pool_kernel_w, int pool_stride_h, int pool_stride_w);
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
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.kernel_size[1],
            self.conv.stride[0], self.conv.stride[1],
            self.pool.kernel_size[0], self.pool.kernel_size[1],
            self.pool.stride[0], self.pool.stride[1]
        )