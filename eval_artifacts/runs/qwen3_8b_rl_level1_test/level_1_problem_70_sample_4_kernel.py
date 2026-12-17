import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + bias
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_bias_kernel(
    const float* input,
    const float* weight,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int output_padding_d,
    int output_padding_h,
    int output_padding_w,
    int groups,
    bool use_bias,
    const float* bias,
    int batch_size,
    int input_d,
    int input_h,
    int input_w,
    int output_d,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = batch_size * out_channels * output_d * output_h * output_w;
    if (idx >= total_output_elements) return;

    // Decompose idx into n, c, d, h, w
    int n = idx / (out_channels * output_d * output_h * output_w);
    int remainder = idx % (out_channels * output_d * output_h * output_w);
    int c = remainder / (output_d * output_h * output_w);
    remainder %= (output_d * output_h * output_w);
    int d = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int h = remainder / output_w;
    int w = remainder % output_w;

    // Compute input window start indices
    int input_d_start = d * stride_d - padding_d;
    int input_h_start = h * stride_h - padding_h;
    int input_w_start = w * stride_w - padding_w;

    // Apply dilation
    input_d_start += (dilation_d - 1) * (d / output_padding_d);
    input_h_start += (dilation_h - 1) * (h / output_padding_h);
    input_w_start += (dilation_w - 1) * (w / output_padding_w);

    // Clamp to valid input range
    int input_d_end = input_d_start + kernel_d;
    int input_h_end = input_h_start + kernel_h;
    int input_w_end = input_w_start + kernel_w;

    float sum = 0.0f;

    // Process each group
    for (int g = 0; g < groups; ++g) {
        int in_c_start = c * in_channels / groups + g;
        int in_c_end = in_c_start + in_channels / groups;

        // Process input window elements
        for (int id = input_d_start; id < input_d_end; ++id) {
            if (id < 0 || id >= input_d) continue;
            for (int ih = input_h_start; ih < input_h_end; ++ih) {
                if (ih < 0 || ih >= input_h) continue;
                for (int iw = input_w_start; iw < input_w_end; ++iw) {
                    if (iw < 0 || iw >= input_w) continue;

                    int input_idx = n * in_channels * input_d * input_h * input_w +
                                   in_c_start * input_d * input_h * input_w +
                                   id * input_h * input_w +
                                   ih * input_w +
                                   iw;

                    int weight_idx = g * in_channels / groups * out_channels * kernel_d * kernel_h * kernel_w +
                                     in_c_start * out_channels * kernel_d * kernel_h * kernel_w +
                                     c * kernel_d * kernel_h * kernel_w +
                                     (id - input_d_start) * kernel_h * kernel_w +
                                     (ih - input_h_start) * kernel_w +
                                     (iw - input_w_start);

                    float val = input[input_idx] * weight[weight_idx];
                    sum += val;
                }
            }
        }

        // Apply bias if needed
        if (use_bias) {
            sum += bias[c];
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;
    int dilation_d = dilation;
    int dilation_h = dilation;
    int dilation_w = dilation;
    int output_padding_d = output_padding;
    int output_padding_h = output_padding;
    int output_padding_w = output_padding;
    int groups = in_channels;

    auto output = torch::empty({input.size(0), out_channels, input.size(2) + 2*padding + output_padding, 
                                input.size(3) + 2*padding + output_padding, 
                                input.size(4) + 2*padding + output_padding}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        dilation_d,
        dilation_h,
        dilation_w,
        output_padding_d,
        output_padding_h,
        output_padding_w,
        groups,
        bias.defined(),
        bias.data_ptr<float>(),
        output.size(0),
        input.size(2),
        input.size(3),
        input.size(4),
        output.size(2),
        output.size(3),
        output.size(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation
);
"""

# Load the CUDA extension
conv_transpose3d_bias = load_inline(
    name='conv_transpose3d_bias',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, 
                                                  stride=stride, padding=padding, output_padding=output_padding, 
                                                  dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_bias.conv_transpose3d_bias_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.dilation[0]
        )