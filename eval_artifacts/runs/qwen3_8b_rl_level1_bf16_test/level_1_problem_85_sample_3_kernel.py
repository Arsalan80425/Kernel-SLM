import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused depthwise Conv2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder = remainder % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;

            int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
            int weight_idx = c * kernel_h * kernel_w + kh * kernel_w + kw;
            sum += input[input_idx] * weight[weight_idx];
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(weight.size(0) == 1, "Weight must be single-channel");
    TORCH_CHECK(weight.size(1) == input.size(1), "Channel mismatch");
    TORCH_CHECK(weight.size(2) == kernel_h, "Height kernel mismatch");
    TORCH_CHECK(weight.size(3) == kernel_w, "Width kernel mismatch");

    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Compile and load CUDA extension
depthwise_conv2d = load_inline(
    name='depthwise_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, (kernel_size_h, kernel_size_w), stride=(stride_h, stride_w), padding=(padding_h, padding_w), dilation=(dilation_h, dilation_w), groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h = self.conv2d.kernel_size[0]
        kernel_w = self.conv2d.kernel_size[1]
        stride_h = self.conv2d.stride[0]
        stride_w = self.conv2d.stride[1]
        padding_h = self.conv2d.padding[0]
        padding_w = self.conv2d.padding[1]
        dilation_h = self.conv2d.dilation[0]
        dilation_w = self.conv2d.dilation[1]
        weight = self.conv2d.weight
        return depthwise_conv2d.fused_depthwise_conv2d_cuda(x, weight, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w)