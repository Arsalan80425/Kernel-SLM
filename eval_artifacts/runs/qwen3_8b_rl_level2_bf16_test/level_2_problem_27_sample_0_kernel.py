import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv3D + HardSwish + GroupNorm + Mean Pooling
source = """
#include <torch/extension.h>

__global__ void fused_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int num_groups, int channels_per_group
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;
    if (idx >= total_elements) return;

    // Compute 5D indices
    int n = idx / (C * D * H * W);
    int rem = idx % (C * D * H * W);
    int c = rem / (D * H * W);
    rem %= (D * H * W);
    int d = rem / (H * W);
    rem %= (H * W);
    int h = rem / W;
    int w = rem % W;

    // Conv3D parameters
    int input_d = d + pad_d;
    int input_h = h + pad_h;
    int input_w = w + pad_w;

    // Compute output indices
    int output_d_start = input_d - kernel_d / 2;
    int output_h_start = input_h - kernel_h / 2;
    int output_w_start = input_w - kernel_w / 2;

    float sum = 0.0f;
    for (int od = output_d_start; od < output_d_start + kernel_d; ++od) {
        for (int oh = output_h_start; oh < output_h_start + kernel_h; ++oh) {
            for (int ow = output_w_start; ow < output_w_start + kernel_w; ++ow) {
                int input_d_ = od;
                int input_h_ = oh;
                int input_w_ = ow;
                if (input_d_ < 0 || input_d_ >= D || input_h_ < 0 || input_h_ >= H || input_w_ < 0 || input_w_ >= W) continue;
                sum += input[input_d_ * H * W + input_h_ * W + input_w_];
            }
        }
    }

    // HardSwish
    float x = sum / (kernel_d * kernel_h * kernel_w);
    float hardswish = x * __fdiv_rn(1.0f + (x + 3.0f) / 6.0f);

    // GroupNorm
    int group_idx = c / channels_per_group;
    int group_offset = group_idx * channels_per_group;
    float mean = 0.0f;
    float variance = 0.0f;
    int elements_in_group = D * H * W;

    for (int i = 0; i < elements_in_group; ++i) {
        int input_d_ = (d + i) % D;
        int input_h_ = (h + i / D) % H;
        int input_w_ = (w + i % D) % W;
        mean += input[input_d_ * H * W + input_h_ * W + input_w_];
        variance += input[input_d_ * H * W + input_h_ * W + input_w_] * input[input_d_ * H * W + input_h_ * W + input_w_];
    }

    mean /= elements_in_group;
    variance = (variance / elements_in_group) - (mean * mean);
    float inv_std = rsqrtf(variance + 1e-5f);

    // Apply GroupNorm
    float normalized = (hardswish - mean) * inv_std;
    output[group_idx * N + n] = normalized;
}

torch::Tensor fused_op_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int num_groups, int channels_per_group
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    torch::Tensor output = torch::empty({N, num_groups}, input.options());
    int total_elements = N * C * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        num_groups, channels_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int num_groups, int channels_per_group
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        # Get Conv3d parameters
        kernel_size = self.conv.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        
        # Extract parameters from submodule
        num_groups = self.group_norm.num_groups
        channels_per_group = self.group_norm.num_channels_per_group
        
        return fused_ops.fused_op_cuda(
            x,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            num_groups, channels_per_group
        )