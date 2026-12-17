import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv2d_transpose_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_h,
    int output_w,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_h * output_w) return;

    int n = index / (out_channels * output_h * output_w);
    int remaining = index % (out_channels * output_h * output_w);
    int c_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    int c_in = c_out * in_channels / out_channels;
    int group_channels = in_channels / groups;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in_start = h_out * stride_h - padding_h - kh;
        if (h_in_start < 0) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in_start = w_out * stride_w - padding_w - kw;
            if (w_in_start < 0) continue;

            int h_in = h_in_start;
            int w_in = w_in_start;

            if (h_in >= 0 && h_in < input->size(2) && w_in >= 0 && w_in < input->size(3)) {
                int input_idx = n * in_channels * input->size(2) * input->size(3) +
                                c_in * input->size(2) * input->size(3) +
                                h_in * input->size(3) + w_in;
                sum += input[input_idx] * weight[c_out * group_channels * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    int output_idx = n * out_channels * output_h * output_w +
                     c_out * output_h * output_w +
                     h_out * output_w + w_out;
    output[output_idx] = sum;
}

torch::Tensor conv2d_transpose_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_h,
    int64_t padding_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in/G, H, W)");
    TORCH_CHECK(input.size(1) % weight.size(1) == 0, "Input channels must be divisible by group size");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_h = input.size(2);
    int in_w = input.size(3);
    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int groups = in_channels / weight.size(1);

    int output_h = (in_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (in_w + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_transpose_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_h,
        output_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_transpose_cuda(torch::Tensor input, torch::Tensor weight, int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w);
"""

# Load the CUDA extension
conv2d_transpose = load_inline(
    name='conv2d_transpose',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_transpose_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_transpose.conv2d_transpose_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1]
        )