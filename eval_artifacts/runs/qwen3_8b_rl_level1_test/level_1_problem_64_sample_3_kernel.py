import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose1d with bias
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    const float* bias,
    int input_length,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    int n = idx / (out_channels * output_length);
    int c_out = (idx / output_length) % out_channels;
    int l_out = idx % output_length;

    int c_in = c_out * in_channels / out_channels;
    int l_in_start = l_out * stride - padding;
    int num_valid_positions = 0;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int l_in = l_in_start + k;
        if (l_in >= 0 && l_in < input_length) {
            num_valid_positions++;
            sum += input[n * in_channels * input_length + c_in * input_length + l_in];
        }
    }

    float val = (num_valid_positions > 0) ? (sum / num_valid_positions) : 0.0f;
    val += bias[c_out * groups];
    output[idx] = val;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    torch::Tensor bias
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);

    int output_length = (input_length - padding - output_padding) / stride + output_padding + 1;
    auto output = torch::empty({batch_size, out_channels, output_length}, input.options());

    int total_elements = batch_size * out_channels * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        bias.const_data_ptr<float>(),
        input_length,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, int out_channels, int kernel_size, int stride, int padding, int output_padding, int groups, torch::Tensor bias);
"""

# Load the CUDA extension
fused_op = load_inline(
    name='fused_op',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.groups = groups
        self.bias = nn.Parameter(torch.randn(out_channels, groups)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_channels = x.size(1)
        kernel_size = self.groups
        stride = self.groups
        padding = self.groups
        output_padding = self.groups
        return fused_op.conv_transpose1d_cuda(
            x,
            self.bias.size(0),
            kernel_size,
            stride,
            padding,
            output_padding,
            self.groups,
            self.bias if self.bias is not None else torch.tensor([])
        )