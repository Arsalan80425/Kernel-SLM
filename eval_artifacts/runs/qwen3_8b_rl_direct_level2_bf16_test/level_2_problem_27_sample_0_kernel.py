import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3D + HardSwish + GroupNorm + Mean Pooling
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
    float* output,
    int B, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int num_groups, int group_size
) {
    int b = blockIdx.x;
    if (b >= B) return;

    int c = blockIdx.y;
    if (c >= C) return;

    int spatial_start_d = padding_d;
    int spatial_start_h = padding_h;
    int spatial_start_w = padding_w;

    int spatial_end_d = D + padding_d;
    int spatial_end_h = H + padding_h;
    int spatial_end_w = W + padding_w;

    int output_d = (spatial_end_d - kernel_d) / stride_d;
    int output_h = (spatial_end_h - kernel_h) / stride_h;
    int output_w = (spatial_end_w - kernel_w) / stride_w;

    float sum = 0.0f;

    for (int d = spatial_start_d; d < spatial_end_d; d += stride_d) {
        for (int h = spatial_start_h; h < spatial_end_h; h += stride_h) {
            for (int w = spatial_start_w; w < spatial_end_w; w += stride_w) {
                int input_d = d + dilation_d * (kernel_d - 1);
                int input_h = h + dilation_h * (kernel_h - 1);
                int input_w = w + dilation_w * (kernel_w - 1);

                if (input_d >= D || input_h >= H || input_w >= W) continue;

                int input_idx = b * C * D * H * W +
                                c * D * H * W +
                                input_d * H * W +
                                input_h * W +
                                input_w;

                float val = input[input_idx];
                val = val + 3.0f * val * val * val / 100.0f;
                val = val * (val + 3.0f) / 6.0f;

                int group_idx = c / num_groups;
                int group_offset = group_idx * group_size;
                int channel_idx = c % num_groups;

                float mean = __ldg(&group_norm_mean[channel_idx * num_groups]);
                float var = __ldg(&group_norm_var[channel_idx * num_groups]);
                float inv_std = rsqrtf(var + 1e-5f);

                val = (val - mean) * inv_std;

                sum += val;
            }
        }
    }

    sum = warp_reduce_sum(sum);
    if (threadIdx.x == 0) {
        output[b * C + c] = sum / (output_d * output_h * output_w);
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int num_groups, int group_size
) {
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({B, C}, input.options());

    int output_d = (D + 2 * padding_d - dilation_d * (kernel_d - 1)) / stride_d + 1;
    int output_h = (H + 2 * padding_h - dilation_h * (kernel_h - 1)) / stride_h + 1;
    int output_w = (W + 2 * padding_w - dilation_w * (kernel_w - 1)) / stride_w + 1;

    int grid_size = B * C;
    int block_size = 32;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        num_groups, group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w, int dilation_d, int dilation_h, int dilation_w, int num_groups, int group_size);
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
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        dilation = self.conv.dilation
        num_groups = self.group_norm.num_groups
        group_size = self.group_norm.num_channels // num_groups

        return fused_ops.fused_ops_cuda(
            x,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            dilation[0], dilation[1], dilation[2],
            num_groups, group_size
        )