import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + HardSwish + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_hardswish_relu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_h * output_w) return;

    int n = idx / (out_channels * output_h * output_w);
    int c_out = (idx / (output_h * output_w)) % out_channels;
    int h_out = (idx / output_w) % output_h;
    int w_out = idx % output_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_start = h_out * stride_h - padding_h + kh * dilation_h;
        if (h_start < 0 || h_start >= input_h) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_start = w_out * stride_w - padding_w + kw * dilation_w;
            if (w_start < 0 || w_start >= input_w) continue;

            int input_idx = (n * in_channels + c_in) * input_h * input_w + h_start * input_w + w_start;
            sum += weight[c_in * kernel_h * kernel_w + kh * kernel_w + kw] * input[input_idx];
        }
    }

    float val = sum + bias[c_out];
    val = fmaxf(0.0f, fminf(val + 3.0f, 6.0f)) / 6.0f * val;
    output[idx] = val;
}

torch::Tensor fused_conv_hardswish_relu_cuda(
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
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (out_channels, in_channels, kernel_h, kernel_w)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (out_channels,)");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_channels = weight.size(0);
    int stride_h = stride_h ? stride_h : kernel_h;
    int stride_w = stride_w ? stride_w : kernel_w;

    int output_h = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_hardswish_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_hardswish_relu_cuda(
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
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_hardswish_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        padding_h, padding_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        return fused_ops.fused_conv_hardswish_relu_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w
        )