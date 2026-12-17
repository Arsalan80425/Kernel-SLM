import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_k, int H_k, int W_k,
    int D_out, int H_out, int W_out,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int Dilation_d, int Dilation_h, int Dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem = rem % (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int c_in_group = C_in / groups;
    int c_out_group = C_out / groups;
    int c_in_start = c_out * c_in_group;
    int c_in_end = c_in_start + c_in_group;

    float sum = 0.0f;

    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        for (int d = 0; d < D_k; ++d) {
            int d_in_start = d_out * S_d - P_d + d * Dilation_d;
            if (d_in_start < 0 || d_in_start >= D_in) continue;

            for (int h = 0; h < H_k; ++h) {
                int h_in_start = h_out * S_h - P_h + h * Dilation_h;
                if (h_in_start < 0 || h_in_start >= H_in) continue;

                for (int w = 0; w < W_k; ++w) {
                    int w_in_start = w_out * S_w - P_w + w * Dilation_w;
                    if (w_in_start < 0 || w_in_start >= W_in) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in_start * H_in * W_in +
                                    h_in_start * W_in +
                                    w_in_start;

                    int weight_idx = c_out_group * C_in_group * D_k * H_k * W_k +
                                     (c_in - c_in_start) * D_k * H_k * W_k +
                                     d * H_k * W_k +
                                     h * W_k +
                                     w;

                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv3d_cuda(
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
    int D_k = weight.size(2);
    int H_k = weight.size(3);
    int W_k = weight.size(4);

    int D_out = (D_in + 2 * padding_d - dilation_d * (D_k - 1) - 1) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (H_k - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (W_k - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_k, H_k, W_k,
        D_out, H_out, W_out,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(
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
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stride_d = self.conv3d.stride[0]
        stride_h = self.conv3d.stride[1]
        stride_w = self.conv3d.stride[2]
        padding_d = self.conv3d.padding[0]
        padding_h = self.conv3d.padding[1]
        padding_w = self.conv3d.padding[2]
        dilation_d = self.conv3d.dilation[0]
        dilation_h = self.conv3d.dilation[1]
        dilation_w = self.conv3d.dilation[2]
        groups = self.conv3d.groups

        return conv3d_cuda.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.empty(0),
            stride_d,
            stride_h,
            stride_w,
            padding_d,
            padding_h,
            padding_w,
            dilation_d,
            dilation_h,
            dilation_w,
            groups
        )