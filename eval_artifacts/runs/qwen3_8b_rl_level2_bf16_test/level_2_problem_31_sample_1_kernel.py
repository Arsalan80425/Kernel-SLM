import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv + min + add + scale
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float constant_value,
    float scaling_factor,
    float* output,
    int input_channels,
    int output_channels,
    int height_in,
    int width_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_channels * output_h * output_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int c_out = idx / (output_h * output_w);
    int remainder = idx % (output_h * output_w);
    int h_out = remainder / output_w;
    int w_out = remainder % output_w;

    // Calculate input window start
    int h_start = h_out * stride_h;
    int w_start = w_out * stride_w;

    float min_val = FLT_MAX;
    for (int h = 0; h < kernel_h; ++h) {
        for (int w = 0; w < kernel_w; ++w) {
            int h_in = h_start + h;
            int w_in = w_start + w;
            if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                int input_idx = c_out * input_channels * height_in * width_in +
                                h_in * width_in * input_channels +
                                w_in * input_channels +
                                c_out;
                float val = input[input_idx];
                min_val = fminf(min_val, val);
            }
        }
    }

    float scaled_val = fminf(min_val, constant_value) * scaling_factor + bias[c_out];
    output[idx] = scaled_val;
}

torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant_value, float scaling_factor, 
                            int input_channels, int output_channels, int height_in, int width_in, int kernel_h, int kernel_w, 
                            int stride_h, int stride_w, int output_h, int output_w) {
    auto output = torch::empty({input.size(0), output_channels, output_h, output_w}, input.options());
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        constant_value,
        scaling_factor,
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        height_in,
        width_in,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        output_h,
        output_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant_value, float scaling_factor, 
                            int input_channels, int output_channels, int height_in, int width_in, int kernel_h, int kernel_w, 
                            int stride_h, int stride_w, int output_h, int output_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Get parameters from self
        weight = self.conv.weight
        bias = self.bias
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        padding_h, padding_w = self.conv.padding
        height_in, width_in = x.size(2), x.size(3)
        output_h = (height_in + 2 * padding_h - kernel_h) // stride_h + 1
        output_w = (width_in + 2 * padding_w - kernel_w) // stride_w + 1

        # Call fused CUDA kernel
        return fused_ops.fused_op_cuda(
            x,
            weight,
            bias,
            self.constant_value,
            self.scaling_factor,
            self.conv.in_channels,
            self.conv.out_channels,
            height_in,
            width_in,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            output_h,
            output_w
        )