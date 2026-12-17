import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d with weight and bias
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, 
    int N, int C_in, int D_in, int W_in, int H_in,
    int C_out, int D_out, int W_out, int H_out,
    int kernel_d, int kernel_w, int kernel_h,
    int stride_d, int stride_w, int stride_h,
    int padding_d, int padding_w, int padding_h,
    int output_padding_d, int output_padding_w, int output_padding_h,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * W_out * H_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * D_out * W_out * H_out);
    int remaining = idx % (C_out * D_out * W_out * H_out);
    int c_out = remaining / (D_out * W_out * H_out);
    remaining %= (D_out * W_out * H_out);
    int d_out = remaining / (W_out * H_out);
    remaining %= (W_out * H_out);
    int w_out = remaining / H_out;
    int h_out = remaining % H_out;

    // Calculate input dimensions
    int input_d = d_out * stride_d - output_padding_d;
    input_d = (input_d - kernel_d + 1 + 2 * padding_d) / stride_d;
    input_d = max(input_d, 0);
    input_d = min(input_d, D_in - kernel_d + 1 + 2 * padding_d);

    int input_w = w_out * stride_w - output_padding_w;
    input_w = (input_w - kernel_w + 1 + 2 * padding_w) / stride_w;
    input_w = max(input_w, 0);
    input_w = min(input_w, W_in - kernel_w + 1 + 2 * padding_w);

    int input_h = h_out * stride_h - output_padding_h;
    input_h = (input_h - kernel_h + 1 + 2 * padding_h) / stride_h;
    input_h = max(input_h, 0);
    input_h = min(input_h, H_in - kernel_h + 1 + 2 * padding_h);

    // Calculate input channels
    int c_in = c_out * C_in / C_out;

    // Calculate output position
    int output_idx = n * C_out * D_out * W_out * H_out +
                     c_out * D_out * W_out * H_out +
                     d_out * W_out * H_out +
                     w_out * H_out +
                     h_out;

    // Compute sum over kernel
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d_start = input_d - kd;
        if (input_d_start < 0 || input_d_start >= D_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w_start = input_w - kw;
            if (input_w_start < 0 || input_w_start >= W_in) continue;
            for (int kh = 0; kh < kernel_h; ++kh) {
                int input_h_start = input_h - kh;
                if (input_h_start < 0 || input_h_start >= H_in) continue;

                int input_idx = input_d_start * W_in * H_in * C_in +
                                input_w_start * H_in * C_in +
                                input_h_start * C_in +
                                c_in * D_in * W_in * H_in;

                float weight_idx = (c_out * C_in / C_out) * kernel_d * kernel_w * kernel_h +
                                   kd * kernel_w * kernel_h +
                                   kw * kernel_h +
                                   kh;

                float val = input[input_idx] * weight[weight_idx];
                if (bias) val += bias[c_out * C_out / C_out];
                sum += val;
            }
        }
    }

    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_w, int kernel_h,
    int stride_d, int stride_w, int stride_h,
    int padding_d, int padding_w, int padding_h,
    int output_padding_d, int output_padding_w, int output_padding_h,
    int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int W_in = input.size(3);
    int H_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_size = kernel_d * kernel_w * kernel_h;
    int stride = stride_d * stride_w * stride_h;
    int padding = padding_d * padding_w * padding_h;
    int output_padding = output_padding_d * output_padding_w * output_padding_h;

    int D_out = (D_in - kernel_d + 2 * padding_d - output_padding_d) / stride_d + 1;
    int W_out = (W_in - kernel_w + 2 * padding_w - output_padding_w) / stride_w + 1;
    int H_out = (H_in - kernel_h + 2 * padding_h - output_padding_h) / stride_h + 1;

    torch::Tensor output = torch::empty({N, C_out, D_out, W_out, H_out}, input.options());

    int total_elements = N * C_out * D_out * W_out * H_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, W_in, H_in,
        C_out, D_out, W_out, H_out,
        kernel_d, kernel_w, kernel_h,
        stride_d, stride_w, stride_h,
        padding_d, padding_w, padding_h,
        output_padding_d, output_padding_w, output_padding_h,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_w, int kernel_h,
    int stride_d, int stride_w, int stride_h,
    int padding_d, int padding_w, int padding_h,
    int output_padding_d, int output_padding_w, int output_padding_h,
    int groups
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
        kernel_size = self.conv_transpose3d.kernel_size
        stride = self.conv_transpose3d.stride
        padding = self.conv_transpose3d.padding
        output_padding = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups
        bias = self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([], dtype=x.dtype, device=x.device)

        return conv_transpose3d.conv_transpose3d_cuda(
            x, self.conv_transpose3d.weight, bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2],
            groups
        )