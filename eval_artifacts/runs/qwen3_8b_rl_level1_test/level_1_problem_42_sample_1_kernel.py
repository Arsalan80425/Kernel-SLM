import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused MaxPool2d
source = """
#include <torch/extension.h>

__global__ void maxpool2d_kernel(const float* input, float* output, int N, int C, int H_in, int W_in, int H_out, int W_out, int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;

    float max_val = -INFINITY;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;

            int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }

    output[idx] = max_val;
}

torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, kernel_size,
        stride, stride,
        padding, padding,
        dilation, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Compile and load the CUDA extension
fused_maxpool = load_inline(
    name='fused_maxpool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_maxpool.maxpool2d_cuda(x, self.maxpool.kernel_size[0], self.maxpool.stride[0], self.maxpool.padding[0], self.maxpool.dilation[0])