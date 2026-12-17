import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused Conv3d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kW, int kH, int kD,
    int S, int P, int Dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Decompose the index into output dimensions
    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window boundaries
    int d_start = d_out * S - P;
    int h_start = h_out * S - P;
    int w_start = w_out * S - P;

    // Apply dilation
    d_start += (d_out * Dilation) * (kD - 1);
    h_start += (h_out * Dilation) * (kH - 1);
    w_start += (w_out * Dilation) * (kW - 1);

    // Clamp to valid input range
    d_start = max(0, min(d_start, D_in - kD));
    h_start = max(0, min(h_start, H_in - kH));
    w_start = max(0, min(w_start, W_in - kW));

    float sum = 0.0f;

    // Perform 3D convolution sum
    for (int dd = 0; dd < kD; ++dd) {
        int d_in = d_start + dd * Dilation;
        if (d_in >= D_in) break;

        for (int dh = 0; dh < kH; ++dh) {
            int h_in = h_start + dh * Dilation;
            if (h_in >= H_in) break;

            for (int dw = 0; dw < kW; ++dw) {
                int w_in = w_start + dw * Dilation;
                if (w_in >= W_in) break;

                // Calculate input channel index
                int c_in = c_out * groups + threadIdx.y;
                if (c_in >= C_in) break;

                // Calculate weight index
                int weight_idx = c_in * (kD * kH * kW) + dd * kH * kW + dh * kW + dw;
                float w = weight[weight_idx];

                // Calculate input offset
                int input_idx = n * C_in * D_in * H_in * W_in + 
                              c_in * D_in * H_in * W_in + 
                              d_in * H_in * W_in + 
                              h_in * W_in + 
                              w_in;

                sum += w * input[input_idx];
            }
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[c_out * groups];
    }

    output[idx] = sum;
}

torch::Tensor fused_conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride,
    int64_t padding,
    int64_t dilation
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kW = weight.size(2);
    int kH = weight.size(3);
    int kD = weight.size(4);
    int C_out = weight.size(1);
    int groups = C_in / C_out;

    int D_out = (D_in + 2 * padding - kD * dilation) / stride + 1;
    int H_out = (H_in + 2 * padding - kH * dilation) / stride + 1;
    int W_out = (W_in + 2 * padding - kW * dilation) / stride + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kW, kH, kD,
        stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int64_t stride, int64_t padding, int64_t dilation);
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
        return fused_conv3d.fused_conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([], dtype=x.dtype),
            self.conv3d.stride[0],
            self.conv3d.padding[0],
            self.conv3d.dilation[0]
        )