import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv3d with bias
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder = remainder % (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder = remainder % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window indices
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Apply dilation
    d_start += (d_out + 1) * dilation_d;
    h_start += (h_out + 1) * dilation_h;
    w_start += (w_out + 1) * dilation_w;

    // Calculate sum for current output position
    float sum = 0.0f;

    // Loop over kernel dimensions
    for(int kd = 0; kd < D_kernel; kd++) {
        int d_in = d_start + kd * dilation_d;
        if(d_in < padding_d || d_in >= D_in + padding_d) continue;

        for(int kh = 0; kh < H_kernel; kh++) {
            int h_in = h_start + kh * dilation_h;
            if(h_in < padding_h || h_in >= H_in + padding_h) continue;

            for(int kw = 0; kw < W_kernel; kw++) {
                int w_in = w_start + kw * dilation_w;
                if(w_in < padding_w || w_in >= W_in + padding_w) continue;

                // Calculate input channel index
                int c_in = (c_out * C_in) / C_out + (kd * H_kernel * W_kernel + kh * W_kernel + kw) / W_kernel;

                // Calculate weight index
                int weight_idx = (c_out * C_in + c_in) * D_kernel * H_kernel * W_kernel +
                                 (kd * H_kernel * W_kernel + kh * W_kernel + kw);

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

    // Apply bias if present
    int bias_idx = c_out * groups;
    output[idx] = sum + (bias ? bias[bias_idx] : 0.0f);
}

torch::Tensor fused_conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int C_out = weight.size(0);
    int D_kernel = weight.size(2);
    int H_kernel = weight.size(3);
    int W_kernel = weight.size(4);
    int D_out = (D_in + 2*padding_d - dilation_d*(D_kernel-1) -1)/stride_d +1;
    int H_out = (H_in + 2*padding_h - dilation_h*(H_kernel-1) -1)/stride_h +1;
    int W_out = (W_in + 2*padding_w - dilation_w*(W_kernel-1) -1)/stride_w +1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size -1) / block_size;

    fused_conv3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w, int dilation_d, int dilation_h, int dilation_w, int groups);
"""

# Load the CUDA extension
fused_conv3d = load_inline(
    name='fused_conv3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv3d.kernel_size
        stride = self.conv3d.stride
        padding = self.conv3d.padding
        dilation = self.conv3d.dilation
        groups = self.conv3d.groups
        bias = self.conv3d.bias if self.conv3d.bias is not None else None

        return fused_conv3d.fused_conv3d_cuda(
            x,
            self.conv3d.weight,
            bias,
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            dilation[0],
            dilation[1],
            dilation[2],
            groups
        )