import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool has_bias,
    const float* bias,
    int input_stride_n,
    int input_stride_c,
    int input_stride_h,
    int input_stride_w,
    int weight_stride_oc,
    int weight_stride_ic,
    int weight_stride_kh,
    int weight_stride_kw,
    int output_stride_n,
    int output_stride_c,
    int output_stride_h,
    int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    int n = idx / (out_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % out_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int group_size = in_channels / groups;
    int c_in = (c_out % group_size) * groups + c_out / group_size;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_out * stride - kh + padding;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_out * stride - kw + padding;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * input_stride_n + c_in * input_stride_c + h_in * input_stride_h + w_in * input_stride_w;
            sum += input[input_idx] * weight[c_out * weight_stride_oc + c_in * weight_stride_ic + kh * weight_stride_kh + kw * weight_stride_kw];
        }
    }
    if (has_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({input.size(0), out_channels, H_out, W_out}, input.options());

    int batch_size = input.size(0);
    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int weight_stride_oc = weight.stride(0);
    int weight_stride_ic = weight.stride(1);
    int weight_stride_kh = weight.stride(2);
    int weight_stride_kw = weight.stride(3);

    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    int total_elements = batch_size * out_channels * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    bool has_bias = bias.defined();
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        has_bias,
        bias.const_data_ptr<float>() if has_bias else nullptr,
        input_stride_n,
        input_stride_c,
        input_stride_h,
        input_stride_w,
        weight_stride_oc,
        weight_stride_ic,
        weight_stride_kh,
        weight_stride_kw,
        output_stride_n,
        output_stride_c,
        output_stride_h,
        output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups
        )