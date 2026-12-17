import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused Conv3d
source = """
#include <torch/extension.h>

__global__ void fused_conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int depth,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * depth) {
        return;
    }

    int n = idx / (out_channels * depth);
    int remaining = idx % (out_channels * depth);
    int c_out = remaining / depth;
    int d = remaining % depth;

    int c_in = c_out * kernel_size * kernel_size;

    int h_out = (input_height - kernel_size + 2 * padding) / stride + 1;
    int w_out = (input_width - kernel_size + 2 * padding) / stride + 1;

    for (int h_out_idx = 0; h_out_idx < h_out; ++h_out_idx) {
        for (int w_out_idx = 0; w_out_idx < w_out; ++w_out_idx) {
            float sum = 0.0f;
            int h_start = h_out_idx * stride - padding;
            int w_start = w_out_idx * stride - padding;

            for (int k_h = 0; k_h < kernel_size; ++k_h) {
                int h_in = h_start + k_h;
                if (h_in < 0 || h_in >= input_height) continue;
                for (int k_w = 0; k_w < kernel_size; ++k_w) {
                    int w_in = w_start + k_w;
                    if (w_in < 0 || w_in >= input_width) continue;

                    int input_idx = n * in_channels * depth * input_height * input_width +
                                    c_in * depth * input_height * input_width +
                                    d * input_height * input_width +
                                    h_in * input_width +
                                    w_in;
                    sum += input[input_idx] * weight[c_out * kernel_size * kernel_size + k_h * kernel_size + k_w];
                }
            }

            int output_idx = n * out_channels * depth * h_out * w_out +
                             c_out * depth * h_out * w_out +
                             d * h_out * w_out +
                             h_out_idx * w_out +
                             w_out_idx;
            output[output_idx] = sum;
        }
    }
}

torch::Tensor fused_conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int h_out = (input_height - kernel_size + 2 * padding) / stride + 1;
    int w_out = (input_width - kernel_size + 2 * padding) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, depth, h_out, w_out}, input.options());

    int num_output_elements = batch_size * out_channels * depth;
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    fused_conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        depth,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
"""

# Compile and load the CUDA extension
fused_conv3d = load_inline(
    name='fused_conv3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv3d.fused_conv3d_cuda(x, self.conv3d.weight, self.conv3d.stride[1], self.conv3d.padding[1])