import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused transpose conv + scale + maxpool + avgpool + clamp
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, float* output, int N, int C, int D_in, int H_in, int W_in,
                             int D_out, int H_out, int W_out, int kernel_d, int kernel_h, int kernel_w,
                             int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                             float scale, int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
                             int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w,
                             float clamp_min, float clamp_max) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    // 1. Compute transpose conv output index (d, h, w)
    int d = idx / (C * W_out) % D_out;
    int w = idx % W_out;

    int start_d = d * stride_d - padding_d;
    int start_h = (w * stride_w - padding_w) % H_out;
    int start_w = (w * stride_w - padding_w) % W_out;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d = start_d + kd;
        if (input_d < 0 || input_d >= D_in) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = start_h + kh;
            if (input_h < 0 || input_h >= H_in) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = start_w + kw;
                if (input_w < 0 || input_w >= W_in) continue;
                int input_idx = n * C * D_in * H_in * W_in +
                               c * D_in * H_in * W_in +
                               input_d * H_in * W_in +
                               input_h * W_in +
                               input_w;
                float val = input[input_idx] * scale;
                max_val = fmaxf(max_val, val);
            }
        }
    }

    // 2. Apply clamp
    float clamped = fmaxf(fminf(max_val, clamp_max), clamp_min);

    // 3. Write to output
    output[idx] = clamped;
}

torch::Tensor fused_op(torch::Tensor input, int kernel_size, int stride, int padding,
                       float scale, int maxpool_kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    int total_elements = N * C;

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        scale,
        maxpool_kernel_size,
        maxpool_kernel_size,
        maxpool_kernel_size,
        stride,
        stride,
        stride,
        0,
        0,
        0,
        clamp_min,
        clamp_max
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, int kernel_size, int stride, int padding,
                       float scale, int maxpool_kernel_size);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1

    def forward(self, x):
        return fused_ops.fused_op(x, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0],
                               self.scale, self.maxpool.kernel_size)