import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int B, int OC, int H_out, int W_out,
    int IC, int H_in, int W_in,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * OC * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (OC * H_out * W_out);
    int remaining = idx % (OC * H_out * W_out);
    int oc = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;
    int h_in_end = h_in_start + kernel_h;
    int w_in_end = w_in_start + kernel_w;

    // Apply convolution
    float sum = 0.0f;
    for (int g = n * groups; g < n * groups + groups; g++) {
        int ic = (g / OC) * IC / groups;
        for (int h_in = h_in_start; h_in < h_in_end; h_in++) {
            for (int w_in = w_in_start; w_in < w_in_end; w_in++) {
                int i = g % IC;
                int input_idx = ((n * IC + i) * H_in + h_in) * W_in + w_in;
                int weight_idx = ((ic * OC / groups) * OC / groups + oc / groups) * kernel_h * kernel_w + (h_in - h_in_start) * kernel_w + (w_in - w_in_start);
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    sum += bias[oc];
    int output_idx = ((n * OC + oc) * H_out + h_out) * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups
) {
    int B = input.size(0);
    int IC = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int OC = weight.size(0) / groups;

    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + output_padding_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + output_padding_w + 1;

    auto output = torch::empty({B, OC, H_out, W_out}, input.options());
    int total_elements = B * OC * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, OC, H_out, W_out,
        IC, H_in, W_in,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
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
conv_transpose2d = load_inline(
    name='conv_transpose2d',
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
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.output_padding[1],
            self.conv_transpose2d.groups
        )