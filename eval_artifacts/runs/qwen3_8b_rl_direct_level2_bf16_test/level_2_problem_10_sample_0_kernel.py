import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + MaxPool + Hardtanh + Mean + Tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_maxpool_hardtanh_mean_tanh_kernel(
    const float* input, float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int maxpool_kernel, int maxpool_stride,
    float hardtanh_min, float hardtanh_max,
    int output_H, int output_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_H * output_W) return;

    int n = idx / (C * output_H * output_W);
    int rem = idx % (C * output_H * output_W);
    int c = rem / (output_H * output_W);
    rem = rem % (output_H * output_W);
    int oh = rem / output_W;
    int ow = rem % output_W;

    float max_val = -INFINITY;
    for (int i = 0; i < maxpool_kernel; ++i) {
        for (int j = 0; j < maxpool_kernel; ++j) {
            int h_start = oh * maxpool_stride - padding;
            int w_start = ow * maxpool_stride - padding;
            for (int di = 0; di < kernel_size; ++di) {
                for (int dj = 0; dj < kernel_size; ++dj) {
                    int h = h_start + di;
                    int w = w_start + dj;
                    if (h >= 0 && h < H && w >= 0 && w < W) {
                        float val = input[n * C * H * W + c * H * W + h * W + w];
                        val = fmaxf(hardtanh_min, fminf(val, hardtanh_max));
                        max_val = fmaxf(max_val, val);
                    }
                }
            }
        }
    }

    float mean_val = max_val / (maxpool_kernel * maxpool_kernel);
    output[idx] = tanhf(mean_val);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
                            int maxpool_kernel, int maxpool_stride,
                            float hardtanh_min, float hardtanh_max) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int output_H = (H + 2 * padding - kernel_size) / stride + 1;
    int output_W = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, output_H, output_W}, input.options());

    int total_elements = N * C * output_H * output_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_maxpool_hardtanh_mean_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        maxpool_kernel, maxpool_stride,
        hardtanh_min, hardtanh_max,
        output_H, output_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
                            int maxpool_kernel, int maxpool_stride,
                            float hardtanh_min, float hardtanh_max);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.maxpool.kernel_size[0],
            self.maxpool.stride[0],
            self.hardtanh.min_val,
            self.hardtanh.max_val
        )