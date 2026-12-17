import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for depthwise separable convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_separable_conv_kernel(
    const float* input,
    const float* weight,
    const float* bias,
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

    // Calculate output indices
    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder = remainder % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Compute sum over kernel elements
    float sum = 0.0f;
    for (int h = 0; h < kernel_h; ++h) {
        int h_in = h_start + h * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int w = 0; w < kernel_w; ++w) {
            int w_in = w_start + w * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;

            // Get input and weight indices
            int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
            int weight_idx = c * kernel_h * kernel_w + h * kernel_w + w;
            sum += input[input_idx] * weight[weight_idx];
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[c];
    }

    // Write output
    int output_idx = n * C * H_out * W_out + c * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor depthwise_separable_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    TORCH_CHECK(weight.dim() == 3, "Weight must be 3D (C, kh, kw)");
    TORCH_CHECK(bias.dim() == 1 || bias.dim() == 0, "Bias must be 1D or scalar");

    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_separable_conv_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C,
        H_in,
        W_in,
        H_out,
        W_out,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_separable_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Compile and load the CUDA extension
depthwise_separable_conv = load_inline(
    name='depthwise_separable_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_separable_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, (kernel_size_h, kernel_size_w), stride=(stride_h, stride_w), padding=(padding_h, padding_w), dilation=(dilation_h, dilation_w), groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_separable_conv.depthwise_separable_conv_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1]
        )