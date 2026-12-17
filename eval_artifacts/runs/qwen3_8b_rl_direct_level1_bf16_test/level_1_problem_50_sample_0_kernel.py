import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Pooling
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose_pool_kernel(
    const float* input,
    float* output,
    int input_channels,
    int output_channels,
    int input_width,
    int input_height,
    int output_width,
    int output_height,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= output_channels * output_width * output_height) return;

    int c_out = output_idx / (output_width * output_height);
    int remainder = output_idx % (output_width * output_height);
    int w_out = remainder / output_height;
    int h_out = remainder % output_height;

    int start_w = w_out * stride - padding;
    int start_h = h_out * stride - padding;

    float sum = 0.0f;

    for (int c_in = 0; c_in < input_channels; ++c_in) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = start_w + kw * dilation;
            if (w_in < 0 || w_in >= input_width) continue;

            for (int kh = 0; kh < kernel_size; ++kh) {
                int h_in = start_h + kh * dilation;
                if (h_in < 0 || h_in >= input_height) continue;

                int input_idx = c_in * input_width * input_height + w_in * input_height + h_in;
                sum += input[input_idx];
            }
        }
    }

    sum = warp_reduce_sum(sum);
    if (threadIdx.x == 0) {
        int output_idx = c_out * output_width * output_height + w_out * output_height + h_out;
        output[output_idx] = sum / (kernel_size * kernel_size);
    }
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int input_channels = input.size(1);
    int input_width = input.size(2);
    int input_height = input.size(3);

    int output_width = (input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({input.size(0), output_channels, output_width, output_height}, input.options());

    int total_elements = output_channels * output_width * output_height;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        input_width,
        input_height,
        output_width,
        output_height,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int output_channels, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose_pool = load_inline(
    name='conv_transpose_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)

    def forward(self, x):
        return conv_transpose_pool.conv_transpose_pool_cuda(
            x,
            self.conv1.out_channels,
            self.conv1.kernel_size[0],
            self.conv1.stride[0],
            self.conv1.padding[0],
            self.conv1.dilation[0]
        )