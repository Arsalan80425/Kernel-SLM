import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d and mean reduction
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_mean_kernel(
    const float* input,
    float* output,
    int N, int C, int D_in, int H_in, W_in,
    int C_out, D_out, H_out, W_out,
    int kernel_d, kernel_h, kernel_w,
    int stride_d, stride_h, stride_w,
    int padding_d, padding_h, padding_w,
    int output_padding_d, output_padding_h, output_padding_w,
    int groups,
    int num_output_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output_elements) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_in = c_out * (C / groups) % C;
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;
                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    sum += input[n * C * D_in * H_in * W_in + c_in * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in];
                }
            }
        }
    }

    __shared__ float shared_sum[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    shared_sum[lane] = (threadIdx.x < kernel_d * kernel_h * kernel_w) ? sum : 0.0f;
    __syncthreads();

    for (int offset = 16; offset > 0; offset /= 2) {
        if (lane < offset) {
            shared_sum[lane] += shared_sum[lane + offset];
        }
        __syncthreads();
    }

    if (lane == 0) {
        shared_sum[0] /= (kernel_d * kernel_h * kernel_w);
        output[idx] = shared_sum[0];
    }
}

torch::Tensor conv_transpose3d_mean_cuda(
    torch::Tensor input,
    int C_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2 * padding_d - output_padding_d) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int num_output_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    conv_transpose3d_mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        groups,
        num_output_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_mean_cuda(torch::Tensor input, int C_out, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w, int output_padding_d, int output_padding_h, int output_padding_w, int groups);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_d, kernel_h, kernel_w = self.conv_transpose3d.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose3d.stride
        padding_d, padding_h, padding_w = self.conv_transpose3d.padding
        output_padding_d, output_padding_h, output_padding_w = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups
        
        return conv_ext.conv_transpose3d_mean_cuda(
            x,
            self.conv_transpose3d.out_channels,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            output_padding_d, output_padding_h, output_padding_w,
            groups
        )