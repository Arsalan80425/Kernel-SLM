import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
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
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int dilation_D,
    int dilation_H,
    int dilation_W,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input indices
    int c_in = c_out * C_in / C_out;
    int d_start = d_out * stride_D - padding_D;
    int h_start = h_out * stride_H - padding_H;
    int w_start = w_out * stride_W - padding_W;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_D; ++kd) {
        int d_in = d_start + kd * dilation_D;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_H; ++kh) {
            int h_in = h_start + kh * dilation_H;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_W; ++kw) {
                int w_in = w_start + kw * dilation_W;
                if (w_in < 0 || w_in >= W_in) continue;

                // Calculate weight index
                int weight_offset = c_in * C_in * kernel_D * kernel_H * kernel_W / groups +
                                   (d_in - d_start) * kernel_H * kernel_W +
                                   kh * kernel_W +
                                   kw;
                sum += input[n * C_in * D_in * H_in * W_out + c_in * D_in * H_in * W_out + d_in * H_in * W_out + h_in * W_out + w_out] *
                       weight[weight_offset];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int dilation_D,
    int dilation_H,
    int dilation_W,
    int groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int C_out = weight.size(1);
    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int D_out = (D_in + 2 * padding_D - dilation_D * (kernel_D - 1) - 1) / stride_D + 1;
    int H_out = (H_in + 2 * padding_H - dilation_H * (kernel_H - 1) - 1) / stride_H + 1;
    int W_out = (W_in + 2 * padding_W - dilation_W * (kernel_W - 1) - 1) / stride_W + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        C_out,
        D_out,
        H_out,
        W_out,
        kernel_D,
        kernel_H,
        kernel_W,
        stride_D,
        stride_H,
        stride_W,
        padding_D,
        padding_H,
        padding_W,
        dilation_D,
        dilation_H,
        dilation_W,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_D, int stride_H, int stride_W, int padding_D, int padding_H, int padding_W, int dilation_D, int dilation_H, int dilation_W, int groups);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_cuda.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.stride[0],
            self.conv3d.stride[1],
            self.conv3d.stride[2],
            self.conv3d.padding[0],
            self.conv3d.padding[1],
            self.conv3d.padding[2],
            self.conv3d.dilation[0],
            self.conv3d.dilation[1],
            self.conv3d.dilation[2],
            self.conv3d.groups
        )