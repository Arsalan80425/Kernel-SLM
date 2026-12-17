import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d + Add + HardSwish
source = """
#include <torch/extension.h>

__global__ void conv_transpose_add_hardswish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_batch, int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_batch * output_channels * output_depth * output_height * output_width;
    if (idx >= total_elements) return;

    // Calculate 5D indices
    int b = idx / (output_channels * output_depth * output_height * output_width);
    int remainder = idx % (output_channels * output_depth * output_height * output_width);
    int c = remainder / (output_depth * output_height * output_width);
    remainder %= (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    // Calculate input window start positions
    int id_start = d * stride_d - padding_d;
    int ih_start = h * stride_h - padding_h;
    int iw_start = w * stride_w - padding_w;

    // Compute sum over input window
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = id_start + kd;
        if (id < 0 || id >= input_depth) continue;
        
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = ih_start + kh;
            if (ih < 0 || ih >= input_height) continue;
            
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = iw_start + kw;
                if (iw < 0 || iw >= input_width) continue;
                
                int input_idx = ((b * input_channels + c) * input_depth + id) * input_height * input_width + ih * input_width + iw;
                sum += input[input_idx] * weight[kd * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    // Add bias
    sum += bias[c];

    // Apply HardSwish
    float shifted = sum + 3.0f;
    float clamped = fminf(fmaxf(shifted, 0.0f), 6.0f);
    float hardswish = sum * (clamped / 6.0f);

    // Write output
    int output_idx = ((b * output_channels + c) * output_depth + d) * output_height * output_width + h * output_width + w;
    output[output_idx] = hardswish;
}

torch::Tensor conv_transpose_add_hardswish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_channels = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;
    int output_padding_d = output_padding;
    int output_padding_h = output_padding;
    int output_padding_w = output_padding;

    // Calculate output dimensions using ConvTranspose3d formula
    int output_depth = (input_depth + 2 * padding_d - kernel_d) / stride_d + output_padding_d + 1;
    int output_height = (input_height + 2 * padding_h - kernel_h) / stride_h + output_padding_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w) / stride_w + output_padding_w + 1;

    torch::Tensor output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_add_hardswish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        output.numel() / output_channels, output_channels, output_depth, output_height, output_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_add_hardswish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int output_padding
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_transpose_add_hardswish',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_add_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        output_padding = self.conv_transpose.output_padding[0]
        return conv_ext.conv_transpose_add_hardswish_cuda(
            x, self.conv_transpose.weight, self.bias, 
            kernel_size, stride, padding, output_padding
        )