import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + GroupNorm + Mean
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_group_norm_mean_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int D,
    int H,
    int W,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int num_groups,
    float eps
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int input_offset = batch_idx * in_channels * D * H * W;

    // Conv3d computation
    int output_d = (D - kernel_d) / stride_d + 1;
    int output_h = (H - kernel_h) / stride_h + 1;
    int output_w = (W - kernel_w) / stride_w + 1;

    // GroupNorm parameters
    int channels_per_group = out_channels / num_groups;
    int group_start = (threadIdx.x / channels_per_group) * channels_per_group;
    int group_end = group_start + channels_per_group;

    // Compute sum of squares for each group
    float sum_sq = 0.0f;
    for (int d = 0; d < output_d; ++d) {
        for (int h = 0; h < output_h; ++h) {
            for (int w = 0; w < output_w; ++w) {
                for (int c = group_start; c < group_end; ++c) {
                    int input_d_start = d * stride_d;
                    int input_h_start = h * stride_h;
                    int input_w_start = w * stride_w;
                    int input_offset_c = c * D * H * W;
                    int input_offset_dhw = input_d_start * H * W + input_h_start * W + input_w_start;
                    sum_sq += input[input_offset + input_offset_c + input_offset_dhw] * input[input_offset + input_offset_c + input_offset_dhw];
                }
            }
        }
    }

    // Compute mean and variance
    float mean = sum_sq / (output_d * output_h * output_w * channels_per_group);
    float inv_std = rsqrtf(mean + eps);

    // Write mean to output
    output[batch_idx] = mean;
}

torch::Tensor conv_group_norm_mean_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int num_groups,
    float eps
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, D, H, W)");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int output_d = (D - kernel_d) / stride + 1;
    int output_h = (H - kernel_h) / stride + 1;
    int output_w = (W - kernel_w) / stride + 1;

    auto output = torch::empty({batch_size}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    conv_group_norm_mean_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        output.size(1),
        D,
        H,
        W,
        kernel_d,
        kernel_h,
        kernel_w,
        stride,
        stride,
        stride,
        num_groups,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_group_norm_mean_cuda(torch::Tensor input, int kernel_size, int stride, int num_groups, float eps);
"""

# Load the CUDA extension
conv_group_norm_mean = load_inline(
    name='conv_group_norm_mean',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_group_norm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return conv_group_norm_mean.conv_group_norm_mean_cuda(
            x,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.group_norm.num_groups,
            self.group_norm.eps
        )