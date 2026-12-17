import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose + scaling + GMP
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose_scale_gmp_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, W_in,
    int C_out, int H_out, W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float multiplier,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate output indices
    int c_out = idx / (H_out * W_out);
    int rem = idx % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window start positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    // Loop over kernel window
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = N * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[kh * kernel_w + kw];
            }
        }
    }

    // Apply scaling and GMP
    float scaled_sum = sum * multiplier;
    float gmp1 = scaled_sum / (kernel_h * kernel_w);
    float gmp2 = gmp1 / (kernel_h * kernel_w);

    // Write final output
    int output_idx = c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = gmp2;
}

torch::Tensor conv_transpose_scale_gmp_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    float multiplier,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
) {
    // Calculate output dimensions
    int H_out = (input.size(2) + 2 * padding_h - output_padding_h) / stride_h + output_padding_h;
    int W_out = (input.size(3) + 2 * padding_w - output_padding_w) / stride_w + output_padding_w;
    auto output = torch::empty({input.size(0), weight.size(0), H_out, W_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_scale_gmp_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0), input.size(1), input.size(2), input.size(3),
        weight.size(0), H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        multiplier,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_scale_gmp_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    float multiplier,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
);
"""

# Load CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_scale_gmp_cuda'],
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
        
        return conv_ext.conv_transpose_scale_gmp_cuda(
            x,
            self.conv_transpose.weight,
            self.multiplier,
            kernel_h, kernel_w,
            stride_h, stride_w,
            padding_h, padding_w,
            output_padding_h, output_padding_w
        )