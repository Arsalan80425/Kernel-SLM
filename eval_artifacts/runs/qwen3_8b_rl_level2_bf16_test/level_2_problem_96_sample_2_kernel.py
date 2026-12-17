import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for each operation
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input, float* output,
    int N, int in_C, int in_D, int in_H, int in_W,
    int out_C, int out_D, int out_H, int out_W,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int pad_D, int pad_H, int pad_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_C * out_D * out_H * out_W) return;

    // Calculate output indices
    int n = idx / (out_C * out_D * out_H * out_W);
    int remainder = idx % (out_C * out_D * out_H * out_W);
    int c = remainder / (out_D * out_H * out_W);
    remainder %= (out_D * out_H * out_W);
    int d = remainder / (out_H * out_W);
    remainder %= (out_H * out_W);
    int h = remainder / out_W;
    int w = remainder % out_W;

    // Calculate input indices
    int input_d_start = d * stride_D - pad_D;
    int input_h_start = h * stride_H - pad_H;
    int input_w_start = w * stride_W - pad_W;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int input_d = input_d_start + kd;
                int input_h = input_h_start + kh;
                int input_w = input_w_start + kw;

                if (input_d >= 0 && input_d < in_D &&
                    input_h >= 0 && input_h < in_H &&
                    input_w >= 0 && input_w < in_W) {
                    int input_idx = n * in_C * in_D * in_H * in_W +
                                   c * in_D * in_H * in_W +
                                   input_d * in_H * in_W +
                                   input_h * in_W +
                                   input_w;
                    sum += input[input_idx];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, int out_C,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int pad_D, int pad_H, int pad_W
) {
    int N = input.size(0);
    int in_C = input.size(1);
    int in_D = input.size(2);
    int in_H = input.size(3);
    int in_W = input.size(4);

    int out_D = (in_D + 2 * pad_D - kernel_D) / stride_D + 1;
    int out_H = (in_H + 2 * pad_H - kernel_H) / stride_H + 1;
    int out_W = (in_W + 2 * pad_W - kernel_W) / stride_W + 1;

    auto output = torch::empty({N, out_C, out_D, out_H, out_W}, input.options());
    int total_elements = N * out_C * out_D * out_H * out_W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, in_C, in_D, in_H, in_W,
        out_C, out_D, out_H, out_W,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        pad_D, pad_H, pad_W
    );

    return output;
}

__global__ void scale_maxpool_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_D, int kernel_H, int kernel_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    float max_val = -INFINITY;
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < H; ++j) {
            for (int k = 0; k < W; ++k) {
                int input_idx = n * C * D * H * W + c * D * H * W + i * H * W + j * W + k;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor scale_maxpool_cuda(
    torch::Tensor input, float scale,
    int kernel_D, int kernel_H, int kernel_W
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C}, input.options());
    int total_elements = N * C;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    scale_maxpool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_D, kernel_H, kernel_W
    );

    return output * scale;
}

__global__ void clamp_kernel(
    const float* input, float* output,
    int N, int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    output[idx] = fmaxf(fminf(input[idx], 1.0f), 0.0f);
}

torch::Tensor clamp_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    auto output = torch::empty({N, C}, input.options());
    int total_elements = N * C;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    clamp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int out_C,
                                   int kernel_D, int kernel_H, int kernel_W,
                                   int stride_D, int stride_H, int stride_W,
                                   int pad_D, int pad_H, int pad_W);

torch::Tensor scale_maxpool_cuda(torch::Tensor input, float scale,
                                 int kernel_D, int kernel_H, int kernel_W);

torch::Tensor clamp_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda', 'scale_maxpool_cuda', 'clamp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1

    def forward(self, x):
        x = custom_ops.conv_transpose3d_cuda(
            x, self.conv_transpose.out_channels,
            self.conv_transpose.kernel_size[0], self.conv_transpose.kernel_size[1], self.conv_transpose.kernel_size[2],
            self.conv_transpose.stride[0], self.conv_transpose.stride[1], self.conv_transpose.stride[2],
            self.conv_transpose.padding[0], self.conv_transpose.padding[1], self.conv_transpose.padding[2]
        )
        x = custom_ops.scale_maxpool_cuda(x, self.scale, self.maxpool.kernel_size[0], self.maxpool.kernel_size[1], self.maxpool.kernel_size[2])
        x = custom_ops.clamp_cuda(x)
        return x