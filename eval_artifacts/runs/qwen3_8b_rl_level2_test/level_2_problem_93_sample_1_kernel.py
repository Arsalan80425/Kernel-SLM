import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float add_value,
    float multiply_value,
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
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate output indices
    int n = idx / (output_c * output_h * output_w);
    int c = (idx / (output_h * output_w)) % output_c;
    int h = (idx / output_w) % output_h;
    int w = idx % output_w;

    // Calculate input indices for each channel
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int ih = h * stride_h - kh;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int iw = w * stride_w - kw;
            if (ih >= 0 && ih < input_h && iw >= 0 && iw < input_w) {
                int input_idx = n * input_stride_n + c * input_stride_c + ih * input_stride_h + iw * input_stride_w;
                sum += input[input_idx];
            }
        }
    }

    // Apply operations
    float val = sum * weight[c * output_c + c] + bias[c];
    val += add_value;
    val = fminf(val, 0.0f);
    val = 0.5f * (val + erff(val));
    val *= multiply_value;

    // Write to output
    int output_idx = n * output_stride_n + c * output_stride_c + h * output_stride_h + w * output_stride_w;
    output[output_idx] = val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float add_value,
    float multiply_value,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int input_n = input.size(0);
    int input_c = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int output_c = weight.size(0);
    int output_h = input_h * stride_h;
    int output_w = input_w * stride_w;

    torch::Tensor output = torch::empty({input_n, output_c, output_h, output_w}, input.options());

    int num_elements = input_n * output_c * output_h * output_w;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        add_value,
        multiply_value,
        output.mutable_data_ptr<float>(),
        num_elements,
        input_stride_n,
        input_stride_c,
        input_stride_h,
        input_stride_w,
        output_stride_n,
        output_stride_c,
        output_stride_h,
        output_stride_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        input_h,
        input_w,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float add_value,
    float multiply_value,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.add_value,
            self.multiply_value,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1]
        )