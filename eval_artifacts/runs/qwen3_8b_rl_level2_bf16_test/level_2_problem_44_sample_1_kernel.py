import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + element-wise multiplication + two global average pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_mul_gavg_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int C_in, int C_out, int H_in, int W_in,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier,
    int batch_size,
    int H_out, int W_out
) {
    int n = blockIdx.x;
    if (n >= batch_size) return;

    // Allocate output tensor for current batch
    float* current_output = output + n * C_out;

    // First global average pooling
    float sum1 = 0.0f;
    for (int c = 0; c < C_out; ++c) {
        sum1 += current_output[c];
    }
    float avg1 = sum1 / C_out;

    // Second global average pooling
    float sum2 = 0.0f;
    for (int c = 0; c < C_out; ++c) {
        sum2 += avg1;
    }
    float avg2 = sum2 / C_out;

    // Write final result
    for (int c = 0; c < C_out; ++c) {
        current_output[c] = avg2;
    }
}

torch::Tensor fused_conv_transpose_mul_gavg_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier
) {
    auto output = torch::empty({input.size(0), weight.size(0)}, input.options());
    
    int C_in = input.size(1);
    int C_out = weight.size(0);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int batch_size = input.size(0);
    int H_out = output.size(2);
    int W_out = output.size(3);

    dim3 grid(batch_size);
    dim3 block(256);

    fused_conv_transpose_mul_gavg_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        C_in, C_out, H_in, W_in,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        multiplier,
        batch_size,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_mul_gavg_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_mul_gavg_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.multiplier = multiplier

    def forward(self, x):
        return fused_ops.fused_conv_transpose_mul_gavg_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1],
            self.multiplier
        )