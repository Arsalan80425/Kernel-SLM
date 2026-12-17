import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused depthwise-separable convolution
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_depthwise_pointwise_conv_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    const float* pointwise_bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation
) {
    int output_idx = blockIdx.x;
    int n = output_idx / (C_out * H_out * W_out);
    int c_out = (output_idx / (H_out * W_out)) % C_out;
    int h_out = (output_idx / W_out) % H_out;
    int w_out = output_idx % W_out;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;

    for (int c = 0; c < C_in; ++c) {
        int input_offset = n * C_in * H_in * W_in + c * H_in * W_in;
        int h_in_end = h_in_start + kernel_size * dilation;
        int w_in_end = w_in_start + kernel_size * dilation;

        for (int i = h_in_start; i < h_in_end; i += stride) {
            for (int j = w_in_start; j < w_in_end; j += stride) {
                if (i >= 0 && i < H_in && j >= 0 && j < W_in) {
                    int input_pos = i * W_in + j;
                    int weight_idx = c * kernel_size * kernel_size;
                    float val = input[input_offset + input_pos] * depthwise_weights[weight_idx];
                    sum += val;
                }
            }
        }
    }

    int pointwise_offset = c_out * H_out * W_out;
    int weight_idx = pointwise_offset;
    float val = sum * pointwise_weights[weight_idx];
    output[output_idx] = val + pointwise_bias[c_out];
}

torch::Tensor fused_depthwise_pointwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = pointwise_weights.size(0);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    fused_depthwise_pointwise_conv_kernel<<<total_elements, 1>>>(
        input.const_data_ptr<float>(),
        depthwise_weights.const_data_ptr<float>(),
        pointwise_weights.const_data_ptr<float>(),
        pointwise_bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding, 1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding
);
"""

# Compile and load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_pointwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_depthwise_pointwise_conv_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight,
            self.pointwise.bias,
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0]
        )