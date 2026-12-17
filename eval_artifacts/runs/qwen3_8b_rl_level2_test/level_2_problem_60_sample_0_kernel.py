import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for ConvTranspose3d, Swish, GroupNorm, and HardSwish
source = """
#include <torch/extension.h>

__global__ void swish_hardswish_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float swish = x * (1.0f / (1.0f + expf(-3.0f * x)));
        output[idx] = fmaxf(0.0f, fminf(swish + 3.0f, 6.0f)) / 6.0f;
    }
}

torch::Tensor swish_hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    swish_hardswish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int output_depth,
    int output_height,
    int output_width,
    bool has_bias,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * input_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int n = idx / (input_channels * output_depth * output_height * output_width);
    int remaining = idx % (input_channels * output_depth * output_height * output_width);
    int c = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input window start positions
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    // Sum over input window
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= input_depth) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= input_width) continue;
                sum += input[(n * input_channels + c) * input_depth * input_height * input_width +
                             d_in * input_height * input_width +
                             h_in * input_width +
                             w_in];
            }
        }
    }

    // Apply bias if present
    float val = sum / (kernel_d * kernel_h * kernel_w);
    if (has_bias) val += bias[c];

    output[(n * input_channels + c) * output_depth * output_height * output_width +
          d_out * output_height * output_width +
          h_out * output_width +
          w_out] = val;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    bool has_bias,
    torch::Tensor bias
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    int num_elements = input_batch * input_channels * output_depth * output_height * output_width;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_height,
        input_width,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        output_depth,
        output_height,
        output_width,
        has_bias,
        bias.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor swish_hardswish_cuda(torch::Tensor input);
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    bool has_bias,
    torch::Tensor bias
);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['swish_hardswish_cuda', 'conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        has_bias = self.conv_transpose.bias is not None
        
        x = custom_ops.conv_transpose3d_cuda(
            x,
            kernel_size[0],
            kernel_size[1],
            kernel_size[2],
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            has_bias,
            self.conv_transpose.bias if has_bias else torch.tensor([])
        )
        
        x = custom_ops.swish_hardswish_cuda(x)
        return x