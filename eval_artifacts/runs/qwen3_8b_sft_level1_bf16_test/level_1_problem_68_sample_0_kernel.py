import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    int output_padding_D, int output_padding_H, int output_padding_W,
    int groups, int M,
    float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;

    int n = idx / M;
    int m = idx % M;

    int c_in_group = C / groups;
    int c_out_group = M / groups;
    int c_in = (m % c_out_group) * c_in_group;
    int g = m / c_out_group;

    int kernel_start_D = (m % c_out_group) * stride_D - padding_D;
    int kernel_start_H = (m / c_out_group) * stride_H - padding_H;
    int kernel_start_W = (m % c_out_group) * stride_W - padding_W;

    float val = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        int id = n * C * D * H * W + c_in * D * H * W + (kernel_start_D + kd) * H * W;
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int ih = kernel_start_H + kh;
                int iw = kernel_start_W + kw;
                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                    int input_idx = id + ih * W + iw;
                    val += input[input_idx] * weight[g * c_in_group * kernel_D * kernel_H * kernel_W + kd * kernel_H * kernel_W + kh * kernel_W + kw];
                }
            }
        }
    }

    output[idx] = val + (bias ? bias[g] : 0.0f);
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups,
    torch::Tensor bias
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int M = weight.size(1);
    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int stride_D = stride.size() > 0 ? stride[0] : 1;
    int stride_H = stride.size() > 1 ? stride[1] : 1;
    int stride_W = stride.size() > 2 ? stride[2] : 1;

    int padding_D = padding.size() > 0 ? padding[0] : 0;
    int padding_H = padding.size() > 1 ? padding[1] : 0;
    int padding_W = padding.size() > 2 ? padding[2] : 0;

    int output_padding_D = output_padding.size() > 0 ? output_padding[0] : 0;
    int output_padding_H = output_padding.size() > 1 ? output_padding[1] : 0;
    int output_padding_W = output_padding.size() > 2 ? output_padding[2] : 0;

    auto output = torch::empty({N, M, D + output_padding_D, H + output_padding_H, W + output_padding_W}, input.options());

    int num_blocks = (N * M + 255) / 256;
    int threads_per_block = 256;

    conv_transpose3d_kernel<<<num_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        output_padding_D, output_padding_H, output_padding_W,
        groups,
        bias ? bias.const_data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups,
    torch::Tensor bias
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.output_padding,
            self.conv_transpose3d.groups,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0)
        )