import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for maxpooling
source = """
#include <torch/extension.h>

__global__ void maxpool_kernel(
    const float* input,
    float* output,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int B,
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H_out * W_out) return;

    int b = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder = remainder % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = b * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }
    output[idx] = max_val;
}

torch::Tensor maxpool_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    int B = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({B, C, H_out, W_out}, input.options());
    int total_elements = B * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        B, C, H_in, W_in,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
maxpool_extension = load_inline(
    name='maxpool_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k_h, k_w = self.maxpool.kernel_size
        s_h, s_w = self.maxpool.stride
        p_h, p_w = self.maxpool.padding
        d_h, d_w = self.maxpool.dilation
        return maxpool_extension.maxpool_cuda(x, k_h, k_w, s_h, s_w, p_h, p_w, d_h, d_w)