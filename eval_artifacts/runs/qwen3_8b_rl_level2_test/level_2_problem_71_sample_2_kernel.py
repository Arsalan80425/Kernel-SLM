import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + Div + LeakyReLU
source = """
#include <torch/extension.h>

__global__ void conv_div_leaky_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int channels,
    float divisor,
    float negative_slope
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_h * output_w * channels) return;

    int n = idx / (output_h * output_w);
    int remaining = idx % (output_h * output_w);
    int ow = remaining / output_h;
    int oh = remaining % output_h;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int ih_start = oh * stride_h - kh;
        if (ih_start < 0 || ih_start >= input_h) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int iw_start = ow * stride_w - kw;
            if (iw_start < 0 || iw_start >= input_w) continue;

            int input_idx = (n * channels * input_h * input_w) +
                           (kh * input_w + iw_start) * channels +
                           (ih_start * input_w + iw_start);

            for (int c = 0; c < channels; ++c) {
                sum += input[input_idx + c];
            }
        }
    }

    sum += bias[0];
    sum /= divisor;
    output[idx] = (sum >= 0) ? sum * negative_slope : sum;
}

torch::Tensor conv_div_leaky_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (NCHW)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (KCHW)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int kernel_size = kernel_h * kernel_w;
    int output_h = (H - kernel_h) / stride_h + 1;
    int output_w = (W - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C, output_h, output_w}, input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_div_leaky_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        H,
        W,
        output_h,
        output_w,
        C,
        2.0f,
        0.01f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_div_leaky_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_div_leaky_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.conv_div_leaky_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1]
        )