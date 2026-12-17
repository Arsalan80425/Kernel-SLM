import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d with bias
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input, 
    const float* weight, 
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int kernel_size, 
    int stride, int padding, 
    int dilation, 
    float* bias,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    // Calculate input indices
    float sum = 0.0f;
    int start_n = n;
    int start_c = c_out;
    int start_h = i;
    int start_w = j;

    for (int k = 0; k < C_in; ++k) {
        for (int dh = -dilation; dh <= dilation; dh += dilation) {
            for (int dw = -dilation; dw <= dilation; dw += dilation) {
                int h_in = start_h + dh + k * kernel_size;
                int w_in = start_w + dw + k * kernel_size;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = start_n * C_in * H_in * W_in + k * H_in * W_in + h_in * W_in + w_in;
                    sum += input[input_idx] * weight[k * C_in * kernel_size * kernel_size + c_out * kernel_size * kernel_size + dh + dw * kernel_size];
                }
            }
        }
    }

    output[idx] = sum + (bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input, 
    torch::Tensor weight, 
    torch::Tensor bias,
    int stride, int padding, int dilation
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_size = weight.size(2);

    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, kernel_size, 
        stride, padding, 
        dilation, 
        bias ? bias.const_data_ptr<float>() : nullptr,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input, 
    torch::Tensor weight, 
    torch::Tensor bias,
    int stride, int padding, int dilation
);
"""

# Load the CUDA extension
conv_transpose2d_cuda = load_inline(
    name='conv_transpose2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_cuda.conv_transpose2d_cuda(
            x, 
            self.conv_transpose2d.weight, 
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([], device=x.device, dtype=x.dtype),
            self.conv_transpose2d.stride[0], 
            self.conv_transpose2d.padding[0], 
            self.conv_transpose2d.dilation[0]
        )