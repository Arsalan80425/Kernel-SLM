import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose2d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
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
    int output_padding_h,
    int output_padding_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * input_h * input_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * input_h * input_w);
    int remainder = idx % (out_channels * input_h * input_w);
    int c_out = remainder / (input_h * input_w);
    remainder %= (input_h * input_w);
    int h_out = remainder / input_w;
    int w_out = remainder % input_w;

    // Calculate input channel indices
    int c_in_start = c_out * in_channels / out_channels;
    int c_in_end = (c_out + 1) * in_channels / out_channels;
    int num_input_channels = c_in_end - c_in_start;

    float sum = 0.0f;
    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        // Calculate input window positions
        int h_start = h_out * stride_h - padding_h;
        int w_start = w_out * stride_w - padding_w;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_start + kh;
            if (h_in < 0 || h_in >= input_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_start + kw;
                if (w_in < 0 || w_in >= input_w) continue;

                // Calculate weight indices
                int weight_offset = (c_out * in_channels + c_in) / groups * kernel_h * kernel_w;
                weight_offset += kh * kernel_w + kw;

                // Calculate input indices
                int input_offset = n * in_channels * input_h * input_w;
                input_offset += c_in * input_h * input_w;
                input_offset += h_in * input_w;
                input_offset += w_in;

                sum += input[input_offset] * weight[weight_offset];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_channels = weight.size(1);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    // Calculate output dimensions
    int output_h = (input_h - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int output_w = (input_w - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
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
        output_padding_h,
        output_padding_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w, int groups);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.output_padding[1],
            self.conv_transpose2d.groups
        )