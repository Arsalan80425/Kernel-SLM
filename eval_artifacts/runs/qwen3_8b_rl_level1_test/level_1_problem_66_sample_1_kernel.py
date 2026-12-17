import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(const float* input, const float* weight, float* output, 
                              int N, int C_in, int D_in, int H_in, int W_in,
                              int C_out, int D_out, int H_out, int W_out,
                              int kernel_d, int kernel_h, int kernel_w,
                              int stride_d, int stride_h, int stride_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int d_in_start = d_out * stride_d;
    int h_in_start = h_out * stride_h;
    int w_in_start = w_out * stride_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;

                if (d_in >= D_in || d_in < 0 || h_in >= H_in || h_in < 0 || w_in >= W_in || w_in < 0) {
                    continue;
                }

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_out * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx] * weight[kd * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, 
                          std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation) {
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2 * padding[0] - dilation[0] * (kernel_d - 1) - kernel_d) / stride[0] + 1;
    int H_out = (H_in + 2 * padding[1] - dilation[1] * (kernel_h - 1) - kernel_h) / stride[1] + 1;
    int W_out = (W_in + 2 * padding[2] - dilation[2] * (kernel_w - 1) - kernel_w) / stride[2] + 1;

    auto output = torch::empty({N, weight.size(0), D_out, H_out, W_out}, input.options());

    int total_elements = N * weight.size(0) * D_out * H_out * W_out;
    int threads_per_block = 256;
    int blocks = (total_elements + threads_per_block - 1) / threads_per_block;

    conv3d_kernel<<<blocks, threads_per_block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        weight.size(0), D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride[0], stride[1], stride[2]
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, 
                          std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation);
"""

# Load the CUDA extension
conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stride = list(self.conv3d.stride)
        padding = list(self.conv3d.padding)
        dilation = list(self.conv3d.dilation)
        return conv3d_extension.conv3d_cuda(x, self.conv3d.weight, stride, padding, dilation)