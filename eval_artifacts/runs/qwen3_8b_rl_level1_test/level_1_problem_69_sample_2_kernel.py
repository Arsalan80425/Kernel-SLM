import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int M, int K, int H_out, int W_out,
    int C, int H_in, int W_in,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int dilation_h, int dilation_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K * H_out * W_out) return;

    int k = idx / (H_out * W_out);
    int remainder = idx % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in = k % C;
    int n = k / C;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int ch = 0; ch < kernel_h; ++ch) {
        for (int cw = 0; cw < kernel_w; ++cw) {
            int h_in = start_h + ch * dilation_h;
            int w_in = start_w + cw * dilation_w;

            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                sum += input[n * C * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in] * weight[ch * kernel_w + cw];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int dilation_h,
    int dilation_w
) {
    int M = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int K = weight.size(0);
    int C_out = K / C;

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + output_padding_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + output_padding_w + 1;

    auto output = torch::empty({M, K, H_out, W_out}, input.options());

    int total_elements = M * K * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, H_out, W_out,
        C, H_in, W_in,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        dilation_h, dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int dilation_h,
    int dilation_w
);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        dilation_h, dilation_w = self.conv_transpose2d.dilation
        return fused_conv.fused_conv_transpose2d_cuda(x, self.conv_transpose2d.weight, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w, dilation_h, dilation_w)