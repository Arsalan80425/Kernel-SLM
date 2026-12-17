import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d + Softmax
source = """
#include <torch/extension.h>

__global__ void conv_transpose_softmax_kernel(
    const float* input, float* output,
    int B, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * H * W;
    if (idx >= total_elements) return;

    int b = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float sum = 0.0f;

    for (int g = 0; g < groups; ++g) {
        int c_start = c * kernel_h * kernel_w * groups + g * C / groups;
        int c_end = c_start + kernel_h * kernel_w;

        for (int i = 0; i < kernel_h; ++i) {
            for (int j = 0; j < kernel_w; ++j) {
                int h_start = h - i;
                int w_start = w - j;

                if (h_start >= 0 && w_start >= 0) {
                    int input_idx = b * C * H * W + (c_start + i * kernel_w + j) * H * W + h_start * W + w_start;
                    sum += input[input_idx];
                }
            }
        }
    }

    output[idx] = sum / (kernel_h * kernel_w);
}

torch::Tensor conv_transpose_softmax_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int groups
) {
    auto input_contig = input.contiguous();
    int B = input_contig.size(0);
    int C = input_contig.size(1);
    int H = input_contig.size(2);
    int W = input_contig.size(3);

    auto output = torch::empty({B, C, H, W}, input_contig.options());

    int total_elements = B * C * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_softmax_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_softmax_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int groups
);
"""

# Load the CUDA extension
conv_transpose_softmax = load_inline(
    name='conv_transpose_softmax',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        groups = self.conv_transpose2d.groups
        return conv_transpose_softmax.conv_transpose_softmax_cuda(x, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w, groups)