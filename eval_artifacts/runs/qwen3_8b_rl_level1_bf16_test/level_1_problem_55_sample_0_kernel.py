import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d and Pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_pool_kernel(
    const float* input, const float* weight, float* output,
    int M, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding,
    int group, int S, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * H_out * W_out) return;

    int b = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_in_group = c_out * C_in / C_out;
    int c_in = c_in_group * group + threadIdx.x;

    if (c_in >= C_in) return;

    float sum = 0.0f;
    for (int dh = -padding; dh <= kernel_size - padding; dh++) {
        int h_in_start = h_out * stride - dh;
        if (h_in_start < 0 || h_in_start >= H_in) continue;
        for (int dw = -padding; dw <= kernel_size - padding; dw++) {
            int w_in_start = w_out * stride - dw;
            if (w_in_start < 0 || w_in_start >= W_in) continue;

            int h_in_end = h_in_start + kernel_size * D;
            int w_in_end = w_in_start + kernel_size * D;

            for (int i = h_in_start; i < h_in_end; i += S) {
                for (int j = w_in_start; j < w_in_end; j += S) {
                    int input_idx = b * C_in * H_in * W_in + c_in * H_in * W_in + i * W_in + j;
                    sum += input[input_idx] * weight[c_out * C_in / C_out * kernel_size * kernel_size + c_in - c_in_group * group + (i - h_in_start) * kernel_size + (j - w_in_start)];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input, torch::Tensor weight, int stride, int padding, int kernel_size,
    int pooling_kernel, int pooling_stride, int pooling_padding, int group
) {
    int M = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int kernel_size_out = weight.size(1);
    int D = pooling_kernel;

    int H_out = (H_in - 1) * stride + kernel_size_out - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_size_out - 2 * padding;

    auto output = torch::empty({M, C_out, H_out, W_out}, input.options());

    int total_elements = M * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding,
        group, pooling_stride, D
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int kernel_size,
                                      int pooling_kernel, int pooling_stride, int pooling_padding, int group);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_transpose_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv2d.weight
        bias = self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([], device=x.device)
        return conv_ext.conv_transpose_pool_cuda(
            x, weight, self.conv2d.stride[0], self.conv2d.padding[0], self.conv2d.kernel_size[0],
            self.conv2d.stride[0], self.conv2d.padding[0], self.conv2d.padding[0], self.conv2d.groups
        )