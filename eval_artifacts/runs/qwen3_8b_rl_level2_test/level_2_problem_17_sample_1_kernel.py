import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Conv + InstanceNorm + Divide
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
    }
    return val;
}

__global__ void conv_instnorm_div_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float divide_val,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (idx >= total_elements) return;

    // Compute output indices
    int batch = idx / (out_channels * output_h * output_w);
    int rem = idx % (out_channels * output_h * output_w);
    int ch_out = rem / (output_h * output_w);
    rem %= (output_h * output_w);
    int h_out = rem / output_w;
    int w_out = rem % output_w;

    // Compute input window positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;
    int window_h = h_start + kernel_h;
    int window_w = w_start + kernel_w;

    // Check window boundaries
    if (h_start < 0 || window_h >= input_h || w_start < 0 || window_w >= input_w) {
        output[idx] = 0.0f;
        return;
    }

    // Load weight
    float sum_weight = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        for (int j = 0; j < kernel_w; ++j) {
            int input_idx = ((batch * in_channels + ch_out) * input_h + h_start + i) * input_w + w_start + j;
            sum_weight += weight[ch_out * in_channels * kernel_h * kernel_w + 
                                i * kernel_w + j];
        }
    }

    // Apply weight and bias
    sum_weight = sum_weight / (kernel_h * kernel_w);
    float sum_bias = bias[ch_out];
    float sum_weight_bias = sum_weight + sum_bias;

    // Compute sum of input window
    float sum_input = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        for (int j = 0; j < kernel_w; ++j) {
            int input_idx = ((batch * in_channels + ch_out) * input_h + h_start + i) * input_w + w_start + j;
            sum_input += input[input_idx];
        }
    }

    // Apply instance normalization
    float mean = sum_input / (kernel_h * kernel_w);
    float var = sum_input * sum_input / (kernel_h * kernel_w) - mean * mean;
    var = var * (kernel_h * kernel_w - 1) / (kernel_h * kernel_w - 1);
    float inv_std = 1.0f / sqrtf(var + eps);

    // Compute final output
    float val = (sum_input - mean) * inv_std * sum_weight_bias;
    output[idx] = val / divide_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             torch::Tensor running_mean, torch::Tensor running_var, float eps, float divide_val) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int stride_h = input.stride(2);
    int stride_w = input.stride(3);
    int padding_h = 0;
    int padding_w = 0;
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2*padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2*padding_w - kernel_w) / stride_w + 1;
    
    auto output = torch::empty({input.size(0), out_channels, output_h, output_w}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_instnorm_div_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        divide_val,
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        input_h,
        input_w,
        output_h,
        output_w,
        input.size(0)
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             torch::Tensor running_mean, torch::Tensor running_var, float eps, float divide_val);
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
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.instance_norm.running_mean,
            self.instance_norm.running_var,
            self.instance_norm.eps,
            self.divide_by
        )