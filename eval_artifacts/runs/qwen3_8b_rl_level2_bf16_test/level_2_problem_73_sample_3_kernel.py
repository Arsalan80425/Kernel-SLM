import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + BatchNorm + Scaling
source = """
#include <torch/extension.h>

__global__ void fused_conv_bn_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    float eps,
    float scale,
    float* output,
    int input_batch,
    int input_channels,
    int input_height,
    int input_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_channels,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = input_batch * output_channels * output_height * output_width;
    if (idx >= total_elements) return;

    // Decompose index into 4D tensor dimensions
    int n = idx / (output_channels * output_height * output_width);
    int c_out = (idx / (output_height * output_width)) % output_channels;
    int h_out = (idx / output_width) % output_height;
    int w_out = idx % output_width;

    // Compute input window start indices
    int h_start = h_out * stride_h - (kernel_h - 1)/2;
    int w_start = w_out * stride_w - (kernel_w - 1)/2;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh;
        if (h_in < 0 || h_in >= input_height) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw;
            if (w_in < 0 || w_in >= input_width) continue;
            
            int input_idx = n * input_channels * input_height * input_width +
                           (c_out * input_width + w_in) * input_height +
                           h_in;
            sum += input[input_idx];
        }
    }

    // Apply BatchNorm and scaling
    float inv_std = 1.0f / sqrtf(bn_running_var[c_out] + eps);
    float bn_val = (sum - bn_running_mean[c_out]) * inv_std * bn_weight[c_out] + bn_bias[c_out];
    output[idx] = bn_val * scale;
}

torch::Tensor fused_conv_bn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps,
    float scale
) {
    // Get parameters
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    
    // Get kernel dimensions
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    
    // Calculate output dimensions
    int output_height = (input_height - kernel_h) / 2 + 1;
    int output_width = (input_width - kernel_w) / 2 + 1;
    int output_channels = weight.size(0);
    
    // Create output tensor
    auto output = torch::empty({input_batch, output_channels, output_height, output_width}, input.options());
    
    // Get strides and sizes
    int input_batch_stride = input.stride(0);
    int input_channels_stride = input.stride(1);
    int input_height_stride = input.stride(2);
    int input_width_stride = input.stride(3);
    
    int kernel_h_stride = weight.stride(2);
    int kernel_w_stride = weight.stride(3);
    
    // Launch kernel
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_bn_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        bn_weight.const_data_ptr<float>(),
        bn_bias.const_data_ptr<float>(),
        bn_running_mean.const_data_ptr<float>(),
        bn_running_var.const_data_ptr<float>(),
        eps,
        scale,
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_height,
        input_width,
        kernel_h,
        kernel_w,
        2,  // stride_h
        2,  // stride_w
        output_channels,
        output_height,
        output_width
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_bn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps,
    float scale
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_bn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_conv_bn_scale_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.scaling_factor
        )