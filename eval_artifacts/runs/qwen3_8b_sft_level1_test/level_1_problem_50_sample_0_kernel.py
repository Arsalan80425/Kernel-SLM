import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d with bias and activation
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int out_h,
    int out_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * out_h * out_w) return;

    int n = idx / (C * out_h * out_w);
    int remaining = idx % (C * out_h * out_w);
    int c = remaining / (out_h * out_w);
    remaining %= (out_h * out_w);
    int oh = remaining / out_w;
    int ow = remaining % out_w;

    int i_start = oh * stride_h - pad_h;
    int j_start = ow * stride_w - pad_w;

    float sum = 0.0f;
    for (int di = 0; di < kernel_h; ++di) {
        int i = i_start + di;
        if (i < 0 || i >= H) continue;
        for (int dj = 0; dj < kernel_w; ++dj) {
            int j = j_start + dj;
            if (j < 0 || j >= W) continue;
            int input_idx = n * C * H * W + c * H * W + i * W + j;
            sum += input[input_idx] * weight[di * kernel_w + dj];
        }
    }
    sum += bias[c];
    output[idx] = sum;
}

torch::Tensor fused_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int out_h = (H + 2 * pad_h - kernel_h) / stride_h + 1;
    int out_w = (W + 2 * pad_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, out_h, out_w}, input.options());

    int num_elements = N * C * out_h * out_w;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        out_h, out_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w);
"""

# Compile and load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, num_classes, kernel_size=11, stride=4, padding=2)

    def forward(self, x):
        kernel_h = self.conv1.kernel_size[0]
        kernel_w = self.conv1.kernel_size[1]
        stride_h = self.conv1.stride[0]
        stride_w = self.conv1.stride[1]
        pad_h = self.conv1.padding[0]
        pad_w = self.conv1.padding[1]
        return fused_conv.fused_conv2d_cuda(x, self.conv1.weight, self.conv1.bias, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w)