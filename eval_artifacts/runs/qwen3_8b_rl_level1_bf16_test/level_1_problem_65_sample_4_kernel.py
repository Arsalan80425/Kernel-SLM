import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ConvTranspose2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int groups,
    int kernel_elements,
    bool has_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Compute output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Compute input channel start
    int c_in_start = c_out * C_in / groups;
    int c_in_end = c_in_start + C_in / groups;

    // Compute input spatial start
    int h_in_start = h_out * stride_h - padding_h - output_padding_h;
    int w_in_start = w_out * stride_w - padding_w - output_padding_w;

    float sum = 0.0f;
    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in_start * W_in + w_in_start;
        if (input_idx >= 0 && input_idx < N * C_in * H_in * W_in) {
            int weight_idx = c_in * kernel_elements + (c_out % groups) * (C_in / groups) * kernel_h * kernel_w;
            sum += input[input_idx] * weight[weight_idx];
        }
    }

    if (has_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(1);
    int kernel_elements = kernel_h * kernel_w;

    auto output = torch::empty({N, C_out, H_in + 2*padding_h + output_padding_h, W_in + 2*padding_w + output_padding_w}, input.options());

    int total_elements = N * C_out * output.size(2) * output.size(3);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, output.size(2), output.size(3),
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        groups,
        kernel_elements,
        bias.defined()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups
);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        groups = self.conv_transpose2d.groups
        has_bias = self.conv_transpose2d.bias is not None
        
        return fused_conv.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if has_bias else torch.empty(0),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            output_padding_h,
            output_padding_w,
            groups
        )