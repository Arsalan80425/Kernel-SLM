import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int D, int H, int W,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in = c_out * groups;
    int c_in_split = c_in / groups;
    int c_in_remain = c_in % groups;

    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W) continue;

                int input_idx = n * C * D * H * W + c_in_split * D * H * W + d_in * H * W + h_in * W + w_in;
                int weight_idx = c_in_remain * kernel_d * kernel_h * kernel_w * C_out + kd * kernel_h * kernel_w * C_out + kh * kernel_w * C_out + kw * C_out + c_out;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor output,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int C_out = weight.size(1);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);

    int D_out = (D + 2 * padding_d - kernel_d) / stride_d + 1;
    int H_out = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    output.resize({N, C_out, D_out, H_out, W_out});

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        C_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor output, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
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
        stride_d, stride_h, stride_w = self.conv_transpose3d.stride
        padding_d, padding_h, padding_w = self.conv_transpose3d.padding
        output = torch.empty((x.size(0), self.conv_transpose3d.out_channels, 
                             (x.size(2) + 2*padding_d - self.conv_transpose3d.kernel_size[0])//stride_d +1,
                             (x.size(3) + 2*padding_h - self.conv_transpose3d.kernel_size[1])//stride_h +1,
                             (x.size(4) + 2*padding_w - self.conv_transpose3d.kernel_size[2])//stride_w +1),
                             dtype=x.dtype, device=x.device)
        conv_transpose3d_ext.conv_transpose3d_cuda(x, self.conv_transpose3d.weight, output, stride_d, stride_h, stride_w, padding_d, padding_h, padding_w)
        return output