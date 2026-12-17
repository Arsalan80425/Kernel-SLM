import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D max pooling
source = """
#include <torch/extension.h>

__global__ void maxpool3d_kernel(const float* input, float* output, int N, int C, int D, int H, int W, 
                                 int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w,
                                 int pad_d, int pad_h, int pad_w, int dilation_d, int dilation_h, int dilation_w,
                                 int out_d, int out_h, int out_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * out_d * out_h * out_w) return;

    int n = idx / (C * out_d * out_h * out_w);
    int remainder = idx % (C * out_d * out_h * out_w);
    int c = remainder / (out_d * out_h * out_w);
    remainder %= (out_d * out_h * out_w);
    int dd = remainder / (out_h * out_w);
    remainder %= (out_h * out_w);
    int dh = remainder / out_w;
    int dw = remainder % out_w;

    int start_d = dd * stride_d - pad_d;
    int start_h = dh * stride_h - pad_h;
    int start_w = dw * stride_w - pad_w;

    int max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d = start_d + kd * dilation_d;
        if (d < 0 || d >= D) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h = start_h + kh * dilation_h;
            if (h < 0 || h >= H) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w = start_w + kw * dilation_w;
                if (w < 0 || w >= W) continue;
                int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int pad_d = padding;
    int pad_h = padding;
    int pad_w = padding;
    int dilation_d = dilation;
    int dilation_h = dilation;
    int dilation_w = dilation;

    int out_d = (D + 2 * pad_d - dilation_d * (kernel_d - 1) - kernel_d) / stride_d + 1;
    int out_h = (H + 2 * pad_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int out_w = (W + 2 * pad_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, out_d, out_h, out_w}, input.options());

    int total_elements = N * C * out_d * out_h * out_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w, stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w, dilation_d, dilation_h, dilation_w,
        out_d, out_h, out_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool3d_cuda = load_inline(
    name='maxpool3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super().__init__()
        self.maxpool = nn.MaxPool3d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices, ceil_mode=ceil_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.maxpool.kernel_size
        stride = self.maxpool.stride
        padding = self.maxpool.padding
        dilation = self.maxpool.dilation
        return maxpool3d_cuda.maxpool3d_cuda(x, kernel_size, stride, padding, dilation)