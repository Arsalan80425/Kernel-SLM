import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>

__global__ void conv3d_kernel(const float* input, const float* weight, float* output, 
                              int N, int C_in, int C_out, int D_in, int H_in, int W_in,
                              int D_out, int H_out, int W_out, 
                              int kernel_d, int kernel_h, int kernel_w,
                              int stride_d, int stride_h, int stride_w) {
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

    int c_in = c_out * groups + c_out % groups;  // groups = C_in / groups
    int input_d_start = d_out * stride_d;
    int input_h_start = h_out * stride_h;
    int input_w_start = w_out * stride_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d >= D_in) break;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h >= H_in) break;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w >= W_in) break;
                int input_idx = n * C_in * D_in * H_in * W_in + 
                               c_in * D_in * H_in * W_in + 
                               input_d * H_in * W_in + 
                               input_h * W_in + 
                               input_w;
                int weight_idx = c_out * C_in * kernel_d * kernel_h * kernel_w +
                                 c_in * kernel_d * kernel_h * kernel_w +
                                 kd * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_d, int stride_h, int stride_w) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (C_out, C_in/groups, kernel_d, kernel_h, kernel_w)");
    int groups = input.size(1) / weight.size(1);
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int C_out = weight.size(0);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);
    int D_out = (D_in - kernel_d) / stride_d + 1;
    int H_out = (H_in - kernel_h) / stride_h + 1;
    int W_out = (W_in - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());
    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, C_out, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_d, int stride_h, int stride_w);
"""

conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stride_d = self.conv3d.stride[0]
        stride_h = self.conv3d.stride[1]
        stride_w = self.conv3d.stride[2]
        return conv3d_extension.conv3d_cuda(x, self.conv3d.weight, stride_d, stride_h, stride_w)