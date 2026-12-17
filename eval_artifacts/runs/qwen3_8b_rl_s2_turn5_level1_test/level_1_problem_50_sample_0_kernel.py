import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Pooling with group support
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose_pool_kernel(
    const float* input, float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_h, int output_w,
    int groups, int channels_per_group,
    int input_channels_per_group, int output_channels_per_group) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * groups * output_h * output_w) return;

    int n = idx / (groups * output_h * output_w);
    int remainder = idx % (groups * output_h * output_w);
    int g = remainder / (output_h * output_w);
    remainder = remainder % (output_h * output_w);
    int oh = remainder / output_w;
    int ow = remainder % output_w;

    int input_h_start = oh * stride_h - padding_h;
    int input_w_start = ow * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = input_h_start + kh;
        if (input_h < 0 || input_h >= H) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = input_w_start + kw;
            if (input_w < 0 || input_w >= W) continue;

            int input_idx = n * C * H * W + (g * input_channels_per_group + threadIdx.x) * H * W + input_h * W + input_w;
            sum += input[input_idx];
        }
    }

    int output_idx = n * groups * output_h * output_w + g * output_channels_per_group * output_h * output_w + oh * output_w + ow;
    for (int c = threadIdx.x; c < output_channels_per_group; c += blockDim.x) {
        output[output_idx + c * output_h * output_w] = sum / (kernel_h * kernel_w);
    }
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int groups) {

    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int input_channels_per_group = C / groups;
    int output_channels_per_group = input.size(1) / groups;

    int output_h = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int total_blocks = N * groups * output_h * output_w;
    int threads_per_block = 256;
    int grid_size = (total_blocks + threads_per_block - 1) / threads_per_block;

    conv_transpose_pool_kernel<<<grid_size, threads_per_block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_h, output_w,
        groups, output_channels_per_group,
        input_channels_per_group, output_channels_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int groups);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 96, 11, stride=4, padding=2)

    def forward(self, x):
        return conv_ext.conv_transpose_pool_cuda(
            x,
            self.conv1.kernel_size[0],
            self.conv1.kernel_size[1],
            self.conv1.stride[0],
            self.conv1.stride[1],
            self.conv1.padding[0],
            self.conv1.padding[1],
            self.conv1.groups
        )