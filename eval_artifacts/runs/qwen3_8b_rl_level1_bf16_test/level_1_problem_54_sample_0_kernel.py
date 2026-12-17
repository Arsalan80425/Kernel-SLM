import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int input_d,
    int input_h,
    int input_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = batch_size * out_channels * input_d * input_h * input_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int b = idx / (out_channels * input_d * input_h * input_w);
    int remaining = idx % (out_channels * input_d * input_h * input_w);
    int c_out = remaining / (input_d * input_h * input_w);
    remaining %= (input_d * input_h * input_w);
    int d_out = remaining / (input_h * input_w);
    remaining %= (input_h * input_w);
    int h_out = remaining / input_w;
    int w_out = remaining % input_w;

    // Calculate input start indices
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Apply dilation
    d_start += (kernel_d - 1) * dilation_d;
    h_start += (kernel_h - 1) * dilation_h;
    w_start += (kernel_w - 1) * dilation_w;

    // Compute sum over kernel
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_start + kd * dilation_d;
        if (d_in < 0 || d_in >= input_d) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_start + kh * dilation_h;
            if (h_in < 0 || h_in >= input_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_start + kw * dilation_w;
                if (w_in < 0 || w_in >= input_w) continue;

                // Calculate input channel index
                int c_in = c_out * groups + threadIdx.y;
                if (c_in >= in_channels) break;

                // Calculate input element offset
                int input_offset = b * in_channels * input_d * input_h * input_w +
                                   c_in * input_d * input_h * input_w +
                                   d_in * input_h * input_w +
                                   h_in * input_w +
                                   w_in;

                sum += input[input_offset] * weight[c_out * in_channels * kernel_d * kernel_h * kernel_w +
                                                   c_in * kernel_d * kernel_h * kernel_w +
                                                   kd * kernel_h * kernel_w +
                                                   kh * kernel_w +
                                                   kw];
            }
        }
    }

    // Apply bias and store result
    int output_offset = b * out_channels * input_d * input_h * input_w +
                        c_out * input_d * input_h * input_w +
                        d_out * input_h * input_w +
                        h_out * input_w +
                        w_out;
    output[output_offset] = sum + (bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w
) {
    const int batch_size = input.size(0);
    const int in_channels = input.size(1);
    const int input_d = input.size(2);
    const int input_h = input.size(3);
    const int input_w = input.size(4);
    
    const int out_channels = weight.size(0);
    const int kernel_d = weight.size(2);
    const int kernel_h = weight.size(3);
    const int kernel_w = weight.size(4);
    
    auto output = torch::empty({batch_size, out_channels, input_d, input_h, input_w}, input.options());
    
    const int total_elements = batch_size * out_channels * input_d * input_h * input_w;
    const int threads_per_block = 256;
    const int blocks = (total_elements + threads_per_block - 1) / threads_per_block;
    
    conv3d_kernel<<<blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d,
        kernel_h,
        kernel_w,
        input_d,
        input_h,
        input_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        dilation_d,
        dilation_h,
        dilation_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w
);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_cuda.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.empty(0),
            self.conv3d.stride[0],
            self.conv3d.stride[1],
            self.conv3d.stride[2],
            self.conv3d.padding[0],
            self.conv3d.padding[1],
            self.conv3d.padding[2],
            self.conv3d.dilation[0],
            self.conv3d.dilation[1],
            self.conv3d.dilation[2]
        )