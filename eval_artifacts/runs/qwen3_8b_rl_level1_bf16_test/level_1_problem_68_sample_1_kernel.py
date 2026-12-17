import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ConvTranspose3d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int D_in,
    int W_in,
    int H_in,
    int C_out,
    int D_out,
    int W_out,
    int H_out,
    int kernel_d,
    int kernel_w,
    int kernel_h,
    int stride_d,
    int stride_w,
    int stride_h,
    int pad_d,
    int pad_w,
    int pad_h,
    int output_pad_d,
    int output_pad_w,
    int output_pad_h,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * W_out * H_out) return;

    int n = idx / (C_out * D_out * W_out * H_out);
    int rem = idx % (C_out * D_out * W_out * H_out);
    int c_out = rem / (D_out * W_out * H_out);
    rem = rem % (D_out * W_out * H_out);
    int d_out = rem / (W_out * H_out);
    rem = rem % (W_out * H_out);
    int w_out = rem / H_out;
    int h_out = rem % H_out;

    int c_in_group = c_out * groups;
    int c_in = c_in_group % C_in;

    float sum = 0.0f;
    for (int kd = -pad_d; kd < kernel_d - pad_d; ++kd) {
        int d_in_start = d_out * stride_d - kd;
        if (d_in_start < 0 || d_in_start >= D_in) continue;

        for (int kw = -pad_w; kw < kernel_w - pad_w; ++kw) {
            int w_in_start = w_out * stride_w - kw;
            if (w_in_start < 0 || w_in_start >= W_in) continue;

            for (int kh = -pad_h; kh < kernel_h - pad_h; ++kh) {
                int h_in_start = h_out * stride_h - kh;
                if (h_in_start < 0 || h_in_start >= H_in) continue;

                int input_d = d_in_start;
                int input_w = w_in_start;
                int input_h = h_in_start;

                int input_idx = n * C_in * D_in * W_in * H_in +
                                c_in * D_in * W_in * H_in +
                                input_d * W_in * H_in +
                                input_w * H_in +
                                input_h;

                int weight_idx = c_out * C_in / groups * kernel_d * kernel_w * kernel_h +
                                 c_in * kernel_d * kernel_w * kernel_h +
                                 kd * kernel_w * kernel_h +
                                 kw * kernel_h +
                                 kh;

                float val = input[input_idx] * weight[weight_idx];
                sum += val;
            }
        }
    }

    if (bias) sum += bias[c_out * groups];
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups
) {
    int kernel_d = kernel_size[0];
    int kernel_w = kernel_size[1];
    int kernel_h = kernel_size[2];
    int stride_d = stride[0];
    int stride_w = stride[1];
    int stride_h = stride[2];
    int pad_d = padding[0];
    int pad_w = padding[1];
    int pad_h = padding[2];
    int output_pad_d = output_padding[0];
    int output_pad_w = output_padding[1];
    int output_pad_h = output_padding[2];

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int W_in = input.size(3);
    int H_in = input.size(4);
    int C_out = weight.size(0);
    int D_out = ((D_in - 1) * stride_d - 2 * pad_d + kernel_d + output_pad_d) / stride_d + 1;
    int W_out = ((W_in - 1) * stride_w - 2 * pad_w + kernel_w + output_pad_w) / stride_w + 1;
    int H_out = ((H_in - 1) * stride_h - 2 * pad_h + kernel_h + output_pad_h) / stride_h + 1;

    auto output = torch::empty({N, C_out, D_out, W_out, H_out}, input.options());

    int total_elements = N * C_out * D_out * W_out * H_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        D_in,
        W_in,
        H_in,
        C_out,
        D_out,
        W_out,
        H_out,
        kernel_d,
        kernel_w,
        kernel_h,
        stride_d,
        stride_w,
        stride_h,
        pad_d,
        pad_w,
        pad_h,
        output_pad_d,
        output_pad_w,
        output_pad_h,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding, int64_t groups);
"""

# Load CUDA extension
conv_transpose3d_extension = load_inline(
    name='conv_transpose3d_extension',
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
        kernel_size = list(self.conv_transpose3d.kernel_size)
        stride = list(self.conv_transpose3d.stride)
        padding = list(self.conv_transpose3d.padding)
        output_padding = list(self.conv_transpose3d.output_padding)
        groups = self.conv_transpose3d.groups
        return conv_transpose3d_extension.conv_transpose3d_cuda(x, self.conv_transpose3d.weight, self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0), kernel_size, stride, padding, output_padding, groups)