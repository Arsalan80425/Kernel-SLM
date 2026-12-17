import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose3d CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_width,
    int input_height,
    int output_depth,
    int output_width,
    int output_height,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups,
    int output_channels
) {
    int batch = blockIdx.x;
    if (batch >= input_batch) return;

    int output_idx = batch * output_channels * output_depth * output_width * output_height;
    int input_idx = batch * input_channels * input_depth * input_width * input_height;

    for (int c = blockIdx.y; c < output_channels; c += gridDim.y) {
        if (c >= output_channels) break;

        int input_channel = c * input_channels / output_channels;
        int input_channel_group = c % (input_channels / groups);

        for (int d = threadIdx.x; d < output_depth; d += blockDim.x) {
            int input_d_start = d * stride - padding;
            if (input_d_start < 0 || input_d_start >= input_depth) continue;

            for (int w = threadIdx.y; w < output_width; w += blockDim.y) {
                int input_w_start = w * stride - padding;
                if (input_w_start < 0 || input_w_start >= input_width) continue;

                for (int h = threadIdx.z; h < output_height; h += blockDim.z) {
                    int input_h_start = h * stride - padding;
                    if (input_h_start < 0 || input_h_start >= input_height) continue;

                    float sum = 0.0f;

                    for (int kd = 0; kd < kernel_size; ++kd) {
                        int input_d = input_d_start + kd * dilation;
                        if (input_d < 0 || input_d >= input_depth) continue;

                        for (int kw = 0; kw < kernel_size; ++kw) {
                            int input_w = input_w_start + kw * dilation;
                            if (input_w < 0 || input_w >= input_width) continue;

                            for (int kh = 0; kh < kernel_size; ++kh) {
                                int input_h = input_h_start + kh * dilation;
                                if (input_h < 0 || input_h >= input_height) continue;

                                int input_offset = input_idx + input_channel * input_depth * input_width * input_height + input_d * input_width * input_height + input_w * input_height + input_h;
                                sum += input[input_offset];
                            }
                        }
                    }

                    sum = warp_reduce_sum(sum);

                    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
                        output[output_idx + c * output_depth * output_width * output_height + d * output_width * output_height + w * output_height + h] = sum;
                    }
                }
            }
        }
    }
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups,
    int output_channels
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);

    int output_depth = (input_depth + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;

    auto output = torch::empty({input_batch, output_channels, output_depth, output_width, output_height}, input.options());

    dim3 block(32, 32, 1);
    dim3 grid(input_batch, output_channels / groups);

    conv_transpose3d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_width,
        input_height,
        output_depth,
        output_width,
        output_height,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        output_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int groups, int output_channels);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv3d.kernel_size[0],
            self.conv3d.stride[0],
            self.conv3d.padding[0],
            self.conv3d.dilation[0],
            self.conv3d.groups,
            self.conv3d.out_channels
        )