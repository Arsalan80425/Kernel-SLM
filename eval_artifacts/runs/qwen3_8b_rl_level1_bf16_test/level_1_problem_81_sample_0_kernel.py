import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int M, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int D, int P,
    int H_out, int W_out,
    bool has_bias, const float* bias) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * H_out * W_out) return;

    // Compute output indices
    int b = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window bounds
    int h_start = h_out * S - P;
    int w_start = w_out * S - P;
    int h_end = h_start + K * D;
    int w_end = w_start + K * D;

    float sum = 0.0f;
    for (int i = h_start; i < h_end; i += D) {
        for (int j = w_start; j < w_end; j += D) {
            if (i >= 0 && i < H_in && j >= 0 && j < W_in) {
                int c_in = (c_out + i * W_in + j) % C_in;
                sum += input[b * C_in * H_in * W_in + c_in * H_in * W_in + i * W_in + j] * weight[c_out * C_in + c_in];
            }
        }
    }

    if (has_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    torch::Tensor bias) {

    int M = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int K = weight.size(2);
    int C_out = weight.size(0);

    int H_out = (H_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

    auto output = torch::empty({M, C_out, H_out, W_out}, input.options());

    int num_output_elements = M * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, C_in, H_in, W_in,
        C_out, K, stride, dilation, padding,
        H_out, W_out,
        has_bias, bias.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation, bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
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
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.dilation[0],
            self.conv_transpose2d.bias is not None,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0)
        )