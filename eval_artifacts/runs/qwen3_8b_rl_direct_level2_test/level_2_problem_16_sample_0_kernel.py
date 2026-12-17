import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float add_value,
    float scale,
    float* output,
    int num_elements,
    int input_stride_n,
    int input_stride_c,
    int input_stride_h,
    int input_stride_w,
    int output_stride_n,
    int output_stride_c,
    int output_stride_h,
    int output_stride_w,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int channels_per_group
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate output indices
    int n = idx / (channels_per_group * output_h * output_w);
    int c = (idx / (output_h * output_w)) % channels_per_group;
    int h = (idx / output_w) % output_h;
    int w = idx % output_w;

    // Calculate input indices
    int input_c = c * channels_per_group + c % groups;
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = input_h_start + kh;
            int input_w = input_w_start + kw;
            if (input_h >= 0 && input_h < input_h_dim && input_w >= 0 && input_w < input_w_dim) {
                int input_idx = n * input_stride_n + input_c * input_stride_c + input_h * input_stride_h + input_w * input_stride_w;
                sum += input[input_idx] * weight[kh * kernel_size + kw];
            }
        }
    }

    float val = sum + bias[c] + add_value;
    val = fmaxf(fminf(val, 1.0f), -1.0f);
    output[idx] = val * scale;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float add_value,
    float scale,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int input_n, input_c, input_h, input_w;
    int output_n, output_c, output_h, output_w;

    input_n = input.size(0);
    input_c = input.size(1);
    input_h = input.size(2);
    input_w = input.size(3);

    output_n = input_n;
    output_c = input_c * groups;
    output_h = (input_h + 2 * padding - output_padding) / stride + output_padding;
    output_w = (input_w + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({output_n, output_c, output_h, output_w}, input.options());

    int num_elements = output.numel();
    int channels_per_group = input_c / groups;

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        add_value,
        scale,
        output.mutable_data_ptr<float>(),
        num_elements,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        channels_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float add_value, float scale, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.add_value,
            self.scale,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.groups
        )