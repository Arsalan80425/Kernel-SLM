import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused 3D convolution and activation kernel
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_conv_ops_kernel(
    const float* input, const float* weight, const float* scaling_factor, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int input_depth, int input_height, int input_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_depth, int output_height, int output_width
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Decompose index into output dimensions
    int batch = index / (out_channels * output_depth * output_height * output_width);
    int rem = index % (out_channels * output_depth * output_height * output_width);
    int ch_out = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    // Calculate input window start positions
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Convolution sum
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_start + kd;
        if (d_in < 0 || d_in >= input_depth) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_start + kh;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_start + kw;
                if (w_in < 0 || w_in >= input_width) continue;
                
                // Calculate input channel offset
                int in_c = (ch_out * in_channels) / out_channels;
                int weight_offset = in_c * kernel_d * kernel_h * kernel_w;
                float weight_val = weight[weight_offset + kd * kernel_h * kernel_w + kh * kernel_w + kw];
                
                // Calculate input element position
                int input_idx = batch * in_channels * input_depth * input_height * input_width +
                               in_c * input_depth * input_height * input_width +
                               d_in * input_height * input_width +
                               h_in * input_width +
                               w_in;
                float input_val = input[input_idx];
                
                sum += input_val * weight_val;
            }
        }
    }

    // Apply scaling, tanh, bias, and sigmoid
    float scaled = sum * scaling_factor[ch_out];
    float tanh_val = tanhf(scaled);
    float biased = tanh_val * bias[ch_out];
    output[index] = 1.0f / (1.0f + expf(-biased));
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor scaling_factor, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    int out_channels = weight.size(0);
    int output_depth = (input_depth + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w) / stride_w + 1;
    
    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        scaling_factor.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_depth, input_height, input_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_depth, output_height, output_width
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor scaling_factor, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv.kernel_size
        stride_d, stride_h, stride_w = self.conv.stride
        padding_d, padding_h, padding_w = self.conv.padding
        return fused_ops.fused_ops_cuda(
            x, self.conv.weight, self.scaling_factor, self.bias,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w
        )