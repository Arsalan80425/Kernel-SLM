import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv3d + GroupNorm + Mean
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_group_norm_mean_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* v,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int output_d,
    int output_h,
    int output_w,
    int num_groups,
    int group_size
) {
    int sample = blockIdx.x;
    if (sample >= N) return;

    int input_offset = sample * C * D * H * W;
    int output_offset = sample * num_groups;

    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
        int group_start = g * group_size;
        int group_end = group_start + group_size;

        float sum = 0.0f;
        for (int i = group_start; i < group_end; ++i) {
            int d = i / (H * W);
            int h = (i / W) % H;
            int w = i % W;

            int input_d = d + padding_d;
            int input_h = h + padding_h;
            int input_w = w + padding_w;

            int start_d = input_d - kernel_d / 2;
            int start_h = input_h - kernel_h / 2;
            int start_w = input_w - kernel_w / 2;

            float val = 0.0f;
            for (int kd = 0; kd < kernel_d; ++kd) {
                for (int kh = 0; kh < kernel_h; ++kh) {
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        int dd = start_d + kd;
                        int dh = start_h + kh;
                        int dw = start_w + kw;
                        if (dd >= 0 && dd < D && dh >= 0 && dh < H && dw >= 0 && dw < W) {
                            val += input[input_offset + i * D * H * W + dd * H * W + dh * W + dw];
                        }
                    }
                }
            }
            val *= weight[i] + bias[i];
            val = val * gamma[i] + v[i];
            sum += val * val;
        }

        float mean = sum / group_size;
        output[output_offset + g] = mean;
    }
}

torch::Tensor conv_group_norm_mean_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor v,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int num_groups = C / gamma.size(0);
    int group_size = C / num_groups;

    auto output = torch::empty({N, num_groups}, input.options());

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;
    int output_d = (D + 2 * padding - kernel_d) / stride + 1;
    int output_h = (H + 2 * padding - kernel_h) / stride + 1;
    int output_w = (W + 2 * padding - kernel_w) / stride + 1;

    const int block_size = 32;
    const int grid_size = N;

    conv_group_norm_mean_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        v.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C,
        D,
        H,
        W,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        output_d,
        output_h,
        output_w,
        num_groups,
        group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_group_norm_mean_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor v,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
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
        return fused_ops.conv_group_norm_mean_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.weight,
            self.group_norm.running_var,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )