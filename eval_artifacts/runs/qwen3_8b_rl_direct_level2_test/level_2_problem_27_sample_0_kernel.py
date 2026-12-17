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

__global__ void fused_conv_hardswish_groupnorm_mean_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int B, int C, int D, int H, int W, int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
    int num_groups, float eps
) {
    int b = blockIdx.x;
    if (b >= B) return;

    int c = blockIdx.y;
    if (c >= C) return;

    int group_size = C / num_groups;
    int group_start = (c / group_size) * group_size;
    int group_end = group_start + group_size;

    // Conv3D + HardSwish
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d_start = b * D + group_start + kd;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h_start = input_d_start * H + padding_h + kh;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w_start = input_h_start * W + padding_w + kw;
                if (input_d_start >= 0 && input_d_start < D && input_h_start >= 0 && input_h_start < H && input_w_start >= 0 && input_w_start < W) {
                    int input_idx = input_d_start * H * W + input_h_start * W + input_w_start;
                    float val = input[input_idx];
                    val = val * (val + 3.0f) / 6.0f; // HardSwish
                    sum += val * weight[input_idx];
                }
            }
        }
    }

    // GroupNorm
    float mean = sum / (kernel_d * kernel_h * kernel_w);
    float var = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d_start = b * D + group_start + kd;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h_start = input_d_start * H + padding_h + kh;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w_start = input_h_start * W + padding_w + kw;
                if (input_d_start >= 0 && input_d_start < D && input_h_start >= 0 && input_h_start < H && input_w_start >= 0 && input_w_start < W) {
                    int input_idx = input_d_start * H * W + input_h_start * W + input_w_start;
                    float val = input[input_idx];
                    val = val * (val + 3.0f) / 6.0f; // HardSwish
                    float normalized = (val - mean) / sqrtf(var + eps);
                    normalized = normalized * weight[input_idx] + bias[input_idx];
                    var += normalized * normalized;
                }
            }
        }
    }

    // Mean Pooling
    float final_mean = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d_start = b * D + group_start + kd;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h_start = input_d_start * H + padding_h + kh;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w_start = input_h_start * W + padding_w + kw;
                if (input_d_start >= 0 && input_d_start < D && input_h_start >= 0 && input_h_start < H && input_w_start >= 0 && input_w_start < W) {
                    int input_idx = input_d_start * H * W + input_h_start * W + input_w_start;
                    float val = input[input_idx];
                    val = val * (val + 3.0f) / 6.0f; // HardSwish
                    final_mean += val * weight[input_idx];
                }
            }
        }
    }

    output[b * C + c] = final_mean / (kernel_d * kernel_h * kernel_w);
}

torch::Tensor fused_conv_hardswish_groupnorm_mean_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int num_groups, float eps
) {
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({B, C}, input.options());

    dim3 grid(B, C);
    dim3 block(256);

    fused_conv_hardswish_groupnorm_mean_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        num_groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_hardswish_groupnorm_mean_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int num_groups, float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_hardswish_groupnorm_mean_cuda'],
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
        num_groups = self.group_norm.num_groups
        eps = self.group_norm.eps

        return fused_ops.fused_conv_hardswish_groupnorm_mean_cuda(
            x, self.conv.weight, self.conv.bias if self.conv.bias is not None else torch.empty(0),
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            num_groups, eps
        )