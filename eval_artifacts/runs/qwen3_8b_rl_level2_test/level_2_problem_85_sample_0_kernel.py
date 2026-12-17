import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose, GroupNorm, Scale, MaxPool, and Clamp
source = """
#include <torch/extension.h>

__global__ void fused_conv_groupnorm_scale_maxpool_clamp_kernel(
    const float* input, float* output, const float* scale,
    int N, int C_in, int H_in, int W_in,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int out_h, int out_w, int C_out, int H_out, int W_out,
    int num_groups, int C_per_group,
    int maxpool_kernel_h, int maxpool_kernel_w, int maxpool_stride_h, int maxpool_stride_w,
    float clamp_min, float clamp_max
) {
    int tile_idx = blockIdx.x;
    int n = tile_idx / (out_h * out_w);
    int hw_tile = tile_idx % (out_h * out_w);
    int h_tile = hw_tile / out_w;
    int w_tile = hw_tile % out_w;

    int c_out = blockIdx.y;
    int c_in_start = c_out * C_per_group;
    int c_in_end = min((c_out + 1) * C_per_group, C_in);

    int h_start = h_tile * stride_h;
    int w_start = w_tile * stride_w;

    int maxpool_h_start = h_start / maxpool_stride_h;
    int maxpool_w_start = w_start / maxpool_stride_w;

    float max_val = -INFINITY;
    for (int h = maxpool_h_start; h < maxpool_h_start + maxpool_kernel_h; ++h) {
        for (int w = maxpool_w_start; w < maxpool_w_start + maxpool_kernel_w; ++w) {
            for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
                int input_idx = n * C_in * H_in * W_in +
                                c_in * H_in * W_in +
                                h * W_in +
                                w;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        int input_idx = n * C_in * H_in * W_in +
                        c_in * H_in * W_in +
                        h_tile * maxpool_stride_h * W_in +
                        w_tile * maxpool_stride_w;
        float val = input[input_idx];
        float norm_val = (val - max_val) / (sqrtf(1e-5f) + (val - max_val));
        output[input_idx] = norm_val * scale[c_in] * 0.1f;
    }
}

torch::Tensor fused_conv_groupnorm_scale_maxpool_clamp_cuda(
    torch::Tensor input, torch::Tensor scale,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int out_h, int out_w, int C_out, int H_out, int W_out,
    int num_groups, int C_per_group,
    int maxpool_kernel_h, int maxpool_kernel_w, int maxpool_stride_h, int maxpool_stride_w,
    float clamp_min, float clamp_max
) {
    int total_tiles = N * out_h * out_w;
    int grid_size = total_tiles;
    int block_size = 1 << 10;  // 1024 threads per block

    fused_conv_groupnorm_scale_maxpool_clamp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), scale.data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_h, kernel_w, stride_h, stride_w,
        out_h, out_w, C_out, H_out, W_out,
        num_groups, C_per_group,
        maxpool_kernel_h, maxpool_kernel_w, maxpool_stride_h, maxpool_stride_w,
        clamp_min, clamp_max
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_groupnorm_scale_maxpool_clamp_cuda(
    torch::Tensor input, torch::Tensor scale,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int out_h, int out_w, int C_out, int H_out, int W_out,
    int num_groups, int C_per_group,
    int maxpool_kernel_h, int maxpool_kernel_w, int maxpool_stride_h, int maxpool_stride_w,
    float clamp_min, float clamp_max
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_groupnorm_scale_maxpool_clamp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        out_h = self.conv.output_size[0]
        out_w = self.conv.output_size[1]
        C_out = self.conv.out_channels
        H_out = self.conv.output_size[0]
        W_out = self.conv.output_size[1]
        num_groups = self.group_norm.num_groups
        C_per_group = self.group_norm.num_channels_per_group
        maxpool_kernel_h = self.maxpool.kernel_size[0]
        maxpool_kernel_w = self.maxpool.kernel_size[1]
        maxpool_stride_h = self.maxpool.stride[0]
        maxpool_stride_w = self.maxpool.stride[1]

        return fused_ops.fused_conv_groupnorm_scale_maxpool_clamp_cuda(
            x, self.scale,
            kernel_h, kernel_w, stride_h, stride_w,
            out_h, out_w, C_out, H_out, W_out,
            num_groups, C_per_group,
            maxpool_kernel_h, maxpool_kernel_w, maxpool_stride_h, maxpool_stride_w,
            self.clamp_min, self.clamp_max
        )