import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + InstanceNorm2d + divide
source = """
#include <torch/extension.h>

__global__ void fused_conv_inst_norm_divide_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float divide_by,
    int batch_size,
    int in_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_h,
    int output_w,
    int out_channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (idx >= total_elements) return;

    int n = idx / (out_channels * output_h * output_w);
    int c = (idx / (output_h * output_w)) % out_channels;
    int h = (idx / output_w) % output_h;
    int w = idx % output_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_n = n;
            int input_c = c;
            int input_h_start = h * stride_h - kh;
            int input_w_start = w * stride_w - kw;
            if (input_h_start < 0 || input_h_start >= input_h || input_w_start < 0 || input_w_start >= input_w) {
                continue;
            }
            sum += input[input_n * in_channels * input_h * input_w + 
                         input_c * input_h * input_w + 
                         input_h_start * input_w + 
                         input_w_start];
        }
    }

    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = 1.0f / sqrtf(var + eps);
    float val = (sum - mean) * inv_std * weight[c] + bias[c];
    output[idx] = val / divide_by;
}

torch::Tensor fused_conv_inst_norm_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float divide_by,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h - kernel_h) / stride_h + 1;
    int output_w = (input_w - kernel_w) / stride_w + 1;
    int out_channels = weight.size(0);

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_inst_norm_divide_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        divide_by,
        batch_size,
        in_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        output_h,
        output_w,
        out_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_inst_norm_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float divide_by,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_inst_norm_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        return fused_ops.fused_conv_inst_norm_divide_cuda(
            x,
            self.conv.weight,
            self.instance_norm.bias,
            self.instance_norm.running_mean,
            self.instance_norm.running_var,
            self.instance_norm.eps,
            self.divide_by,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w
        )