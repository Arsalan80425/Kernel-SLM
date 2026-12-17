import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for optimized ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    int N,
    int C_in,
    int L_in,
    int C_out,
    int L_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    const float* bias,
    int input_stride_n,
    int input_stride_c,
    int input_stride_l,
    int output_stride_n,
    int output_stride_c,
    int output_stride_l
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * L_out) return;

    int n = idx / (C_out * L_out);
    int remainder = idx % (C_out * L_out);
    int c_out = remainder / L_out;
    int l_out = remainder % L_out;

    int c_in_start = c_out * stride - padding;
    int c_in_end = c_in_start + kernel_size;
    float sum = 0.0f;

    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        int l_in_start = l_out * stride - padding;
        int l_in_end = l_in_start + kernel_size * dilation;

        for (int l_in = l_in_start; l_in < l_in_end; l_in += dilation) {
            int input_n = n;
            int input_c = c_in;
            int input_l = l_in;

            if (input_n >= N || input_c >= C_in || input_l >= L_in) continue;

            int input_idx = input_n * input_stride_n + input_c * input_stride_c + input_l * input_stride_l;
            sum += input[input_idx];
        }
    }

    int output_idx = n * output_stride_n + c_out * output_stride_c + l_out * output_stride_l;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    torch::Tensor bias
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = C_in * stride - 2 * padding;
    int L_out = L_in * stride - 2 * padding;

    auto output = torch::empty({N, C_out, L_out}, input.options());

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_l = input.stride(2);
    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_l = output.stride(2);

    int num_blocks = (N * C_out * L_out + 255) / 256;
    conv_transpose1d_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C_in,
        L_in,
        C_out,
        L_out,
        kernel_size,
        stride,
        padding,
        dilation,
        has_bias,
        bias.data_ptr<float>(),
        input_stride_n,
        input_stride_c,
        input_stride_l,
        output_stride_n,
        output_stride_c,
        output_stride_l
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_cuda.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0],
            self.conv1d_transpose.bias is not None,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.empty(0)
        )