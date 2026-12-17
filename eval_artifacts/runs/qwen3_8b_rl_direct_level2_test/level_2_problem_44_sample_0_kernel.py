import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Multiply + Global Average Pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_multiply_gavg_kernel(
    const float* input,
    float* output,
    int B, int C_in, int H_in, W_in,
    int C_out, int H_out, W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier,
    int num_output_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output_elements) return;

    int b = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int ch = 0; ch < C_in; ++ch) {
        for (int i = 0; i < kernel_h; ++i) {
            int h_in = start_h + i;
            if (h_in < 0 || h_in >= H_in) continue;
            for (int j = 0; j < kernel_w; ++j) {
                int w_in = start_w + j;
                if (w_in < 0 || w_in >= W_in) continue;
                int input_idx = b * C_in * H_in * W_in + ch * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];
                sum += val * multiplier;
            }
        }
    }

    int output_idx = b * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum / (kernel_h * kernel_w);
}

torch::Tensor conv_transpose_multiply_gavg_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = input.size(1);
    int H_out = (H_in + 2 * padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({B, C_out, 1, 1}, input.options());

    int num_output_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    conv_transpose_multiply_gavg_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        multiplier,
        num_output_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_multiply_gavg_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w, float multiplier);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_multiply_gavg_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        output_padding_h = self.conv_transpose.output_padding[0]
        output_padding_w = self.conv_transpose.output_padding[1]
        return conv_ext.conv_transpose_multiply_gavg_cuda(x, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w, self.multiplier)