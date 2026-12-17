import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose2d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose2d_kernel(
    const float* input, 
    float* output, 
    const float* weight, 
    const float* bias, 
    int N, int C_out, int H_out, int W_out, 
    int C_in, int H_in, int W_in, 
    int kernel_h, int kernel_w, 
    int stride_h, int stride_w, 
    int padding_h, int padding_w, 
    int dilation_h, int dilation_w, 
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_in_group = c_out % groups;
    int c_out_group = c_out / groups;

    int input_c = c_in_group * C_in / groups;
    int kernel_h_start = h_out * stride_h - padding_h;
    int kernel_w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = kernel_h_start + kh * dilation_h;
        if (input_h < 0 || input_h >= H_in) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = kernel_w_start + kw * dilation_w;
            if (input_w < 0 || input_w >= W_in) continue;

            int input_idx = n * C_in * H_in * W_in + input_c * H_in * W_in + input_h * W_in + input_w;
            float val = input[input_idx];

            int weight_idx = c_out_group * C_in / groups * kernel_h * kernel_w + input_c * kernel_h * kernel_w + kh * kernel_w + kw;
            float weight_val = weight[weight_idx];

            sum += val * weight_val;
        }
    }

    if (bias) {
        sum += bias[c_out_group * C_out / groups + c_out % (C_out / groups)];
    }

    int output_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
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
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int kernel_size = weight.size(1);
    int C_out_per_group = C_out / groups;

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        N, C_out, H_out, W_out,
        C_in, H_in, W_in,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups);
"""

# Load the CUDA extension
conv_transpose2d_cuda = load_inline(
    name='conv_transpose2d_cuda',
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
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        dilation_h, dilation_w = self.conv_transpose2d.dilation
        groups = self.conv_transpose2d.groups
        return conv_transpose2d_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([]),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w,
            groups
        )