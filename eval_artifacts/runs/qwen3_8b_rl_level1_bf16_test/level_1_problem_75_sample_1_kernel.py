import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    int n = idx / (out_channels * H_out * W_out);
    int remaining = idx % (out_channels * H_out * W_out);
    int c = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int group_size = in_channels / groups;
    int in_c = c * group_size;
    int out_c = c;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in_start = h_out * stride_h - kh * dilation_h - padding_h;
        if (h_in_start < 0) h_in_start += padding_h;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in_start = w_out * stride_w - kw * dilation_w - padding_w;
            if (w_in_start < 0) w_in_start += padding_w;

            int h_in_end = h_in_start + dilation_h * (kernel_h - 1);
            int w_in_end = w_in_start + dilation_w * (kernel_w - 1);

            for (int i = h_in_start; i <= h_in_end; i += stride_h) {
                for (int j = w_in_start; j <= w_in_end; j += stride_w) {
                    if (i >= 0 && i < H_in && j >= 0 && j < W_in) {
                        int input_idx = n * in_channels * H_in * W_in + in_c * H_in * W_in + i * W_in + j;
                        float val = input[input_idx] * weight[out_c * group_size * kernel_h * kernel_w + kh * kernel_w + kw];
                        sum += val;
                    }
                }
            }
        }
    }

    if (bias) {
        sum += bias[out_c];
    }

    int output_idx = n * out_channels * H_out * W_out + out_c * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_h = kernel_size[0];
    int kernel_w = kernel_size[1];
    int stride_h = stride[0];
    int stride_w = stride[1];
    int padding_h = padding[0];
    int padding_w = padding[1];
    int dilation_h = dilation[0];
    int dilation_w = dilation[1];

    int out_channels = weight.size(0);
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = batch_size * out_channels * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        H_in,
        W_in,
        H_out,
        W_out,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = list(self.conv_transpose2d.kernel_size)
        stride = list(self.conv_transpose2d.stride)
        padding = list(self.conv_transpose2d.padding)
        dilation = list(self.conv_transpose2d.dilation)
        groups = self.conv_transpose2d.groups
        return conv_transpose2d.conv_transpose2d_cuda(x, self.conv_transpose2d.weight, self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([], device=x.device), kernel_size, stride, padding, dilation, groups)