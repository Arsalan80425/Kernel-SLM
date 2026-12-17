import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose2d + Softmax
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_softmax_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int weight_stride_c_in, int weight_stride_h, int weight_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_h, int output_stride_w,
    int batch_size, int in_channels, int out_channels, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    int n = idx / (out_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % out_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = start_h + kh;
            if (h_in < 0 || h_in >= input.stride(2)) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = start_w + kw;
                if (w_in < 0 || w_in >= input.stride(3)) continue;

                int input_idx = n * input_stride_n + c_in * input_stride_c + h_in * input_stride_h + w_in * input_stride_w;
                int weight_idx = c_out * weight_stride_c_in + c_in * weight_stride_h + kh * weight_stride_w + kw;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_conv_transpose_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int H_out = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({batch_size, weight.size(0), H_out, W_out}, input.options());

    int total_elements = batch_size * weight.size(0) * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        weight.stride(0), weight.stride(1), weight.stride(2),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        batch_size, in_channels, weight.size(0), kernel_h, kernel_w,
        stride_h, stride_w, padding_h, padding_w,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv_transpose_softmax',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_conv_transpose_softmax_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1]
        )