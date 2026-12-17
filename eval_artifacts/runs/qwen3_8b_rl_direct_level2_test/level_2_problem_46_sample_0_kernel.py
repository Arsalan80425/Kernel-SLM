import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, tanh, and average pooling
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float subtract1,
    float subtract2,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_h,
    int output_w,
    int channels,
    int spatial_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * output_h * output_w) return;

    int n = idx / (output_h * output_w);
    int remaining = idx % (output_h * output_w);
    int oh = remaining / output_w;
    int ow = remaining % output_w;

    int input_h_start = oh * stride_h - padding_h;
    int input_w_start = ow * stride_w - padding_w;

    float sum = 0.0f;

    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < kernel_h; ++i) {
            for (int j = 0; j < kernel_w; ++j) {
                int input_h = input_h_start + i;
                int input_w = input_w_start + j;

                if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                    int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
                    float val = input[input_idx];

                    val = val * weight[c * kernel_h * kernel_w + i * kernel_w + j];
                    val += bias[c];
                    val -= subtract1;
                    val = fminf(fmaxf(val, -1.0f), 1.0f);
                    val -= subtract2;

                    sum += val;
                }
            }
        }
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.x == 0) {
        int output_idx = n * output_h * output_w * spatial_size + oh * output_w * spatial_size + ow * spatial_size;
        output[output_idx] = sum / spatial_size;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract1,
    float subtract2,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_h,
    int output_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int channels = weight.size(0);
    int spatial_size = kernel_h * kernel_w;

    auto output = torch::empty({N, channels, output_h, output_w}, input.options());

    int total_elements = N * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        subtract1,
        subtract2,
        output.mutable_data_ptr<float>(),
        N,
        C,
        H,
        W,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_h,
        output_w,
        channels,
        spatial_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract1, float subtract2, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int output_h, int output_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        padding_h = self.conv.padding[0]
        padding_w = self.conv.padding[1]
        output_h = self.conv.output_size[0]
        output_w = self.conv.output_size[1]

        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.subtract1_value,
            self.subtract2_value,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            output_h,
            output_w
        )