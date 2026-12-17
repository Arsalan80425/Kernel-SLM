import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_kernel,
    int H_kernel,
    int W_kernel,
    int S_d,
    int S_h,
    int S_w,
    int P_d,
    int P_h,
    int P_w,
    int D_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window start indices
    int d_start = d_out * S_d - P_d;
    int h_start = h_out * S_h - P_h;
    int w_start = w_out * S_w - P_w;

    float sum = 0.0f;
    
    // Iterate over kernel window
    for (int kd = 0; kd < D_kernel; ++kd) {
        int d_in = d_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;
        
        for (int kh = 0; kh < H_kernel; ++kh) {
            int h_in = h_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int kw = 0; kw < W_kernel; ++kw) {
                int w_in = w_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                // Calculate input channel index
                int c_in = (c_out * C_in + kd) / D_kernel;
                if (c_in >= C_in) break;

                // Calculate weight index
                int weight_idx = c_out * C_in * D_kernel * H_kernel * W_kernel +
                                 c_in * D_kernel * H_kernel * W_kernel +
                                 kd * H_kernel * W_kernel +
                                 kh * W_kernel +
                                 kw;

                // Calculate input index
                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum + (bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int C_out = weight.size(0);
    int D_kernel = kernel_d;
    int H_kernel = kernel_h;
    int W_kernel = kernel_w;
    int S_d = stride_d;
    int S_h = stride_h;
    int S_w = stride_w;
    int P_d = padding_d;
    int P_h = padding_h;
    int P_w = padding_w;
    int D_out = (D_in + 2*P_d - D_kernel)/S_d + 1;
    int H_out = (H_in + 2*P_h - H_kernel)/S_h + 1;
    int W_out = (W_in + 2*P_w - W_kernel)/S_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        C_out,
        D_kernel,
        H_kernel,
        W_kernel,
        S_d,
        S_h,
        S_w,
        P_d,
        P_h,
        P_w,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w);
"""

# Compile and load the CUDA extension
conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_d, kernel_h, kernel_w = self.conv3d.kernel_size
        stride_d, stride_h, stride_w = self.conv3d.stride
        padding_d, padding_h, padding_w = self.conv3d.padding
        return conv3d_extension.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([], device=x.device),
            kernel_d,
            kernel_h,
            kernel_w,
            stride_d,
            stride_h,
            stride_w,
            padding_d,
            padding_h,
            padding_w
        )