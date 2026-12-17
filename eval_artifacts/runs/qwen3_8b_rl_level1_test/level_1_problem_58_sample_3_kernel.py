import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kD, int kH, kW,
    int sD, sH, sW,
    int pD, pH, pW,
    int oD, oH, oW,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Compute input indices
    int c_in = c_out * groups;
    int d_in_start = d_out * sD - pD;
    int h_in_start = h_out * sH - pH;
    int w_in_start = w_out * sW - pW;

    float sum = 0.0f;
    for (int kd = 0; kd < kD; ++kd) {
        for (int kh = 0; kh < kH; ++kh) {
            for (int kw = 0; kw < kW; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;

                // Check if input indices are valid
                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C * D_in * H_in * W_in +
                                    c_in + groups * (d_in * H_in * W_in + h_in * W_in + w_in);
                    sum += input[input_idx];
                }
            }
        }
    }

    // Apply output padding
    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int C_out,
    int kD, int kH, int kW,
    int sD, int sH, int sW,
    int pD, int pH, int pW,
    int oD, int oH, int oW,
    int groups
) {
    auto input_contig = input.contiguous();
    auto output = torch::empty({input_contig.size(0), C_out, input_contig.size(2) * oD, input_contig.size(3) * oH, input_contig.size(4) * oW}, input_contig.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        input_contig.size(0), input_contig.size(1), input_contig.size(2), input_contig.size(3), input_contig.size(4),
        C_out, output.size(2), output.size(3), output.size(4),
        kD, kH, kW,
        sD, sH, sW,
        pD, pH, pW,
        oD, oH, oW,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int C_out,
    int kD, int kH, int kW,
    int sD, int sH, int sW,
    int pD, int pH, int pW,
    int oD, int oH, int oW,
    int groups
);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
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
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.out_channels,
            self.conv_transpose3d.kernel_size[0], self.conv_transpose3d.kernel_size[1], self.conv_transpose3d.kernel_size[2],
            self.conv_transpose3d.stride[0], self.conv_transpose3d.stride[1], self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0], self.conv_transpose3d.padding[1], self.conv_transpose3d.padding[2],
            self.conv_transpose3d.output_padding[0], self.conv_transpose3d.output_padding[1], self.conv_transpose3d.output_padding[2],
            self.conv_transpose3d.groups
        )