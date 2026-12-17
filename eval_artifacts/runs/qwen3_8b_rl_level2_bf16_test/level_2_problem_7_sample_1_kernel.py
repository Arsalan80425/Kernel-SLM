import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution + activations + bias
source = """
#include <torch/extension.h>

__global__ void fused_conv_activations_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_depth,
    int kernel_height,
    int kernel_width,
    int stride_depth,
    int stride_height,
    int stride_width,
    int output_depth,
    int output_height,
    int output_width,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate output coordinates
    int out_idx = idx;
    int out_depth = out_idx / (output_height * output_width);
    int remaining = out_idx % (output_height * output_width);
    int out_height = remaining / output_width;
    int out_width = remaining % output_width;

    // Calculate input start positions
    int in_depth_start = out_depth * stride_depth;
    int in_height_start = out_height * stride_height;
    int in_width_start = out_width * stride_width;

    // Calculate sum of weighted inputs
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_depth; ++kd) {
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kw = 0; kw < kernel_width; ++kw) {
                int in_depth = in_depth_start + kd;
                int in_height = in_height_start + kh;
                int in_width = in_width_start + kw;

                // Check if input position is valid
                if (in_depth >= input_depth || in_height >= input_height || in_width >= input_width) {
                    continue;
                }

                // Calculate input channel index
                int in_channel_idx = (in_depth * input_height * input_width + 
                                     in_height * input_width + in_width) * in_channels;
                
                // Add the contribution from this element
                sum += input[in_channel_idx + blockIdx.y * blockDim.y * in_channels +
                              threadIdx.y * in_channels + blockIdx.z * blockDim.z * in_channels +
                              threadIdx.z * in_channels] * weight[kd * kernel_height * kernel_width +
                                                                 kh * kernel_width + kw];
            }
        }
    }

    // Apply ReLU
    sum = fmaxf(0.0f, sum);
    
    // Apply LeakyReLU
    sum = sum > 0.0f ? sum : 0.01f * sum;
    
    // Apply GELU approximation
    float gelu = 0.5f * sum * (1.0f + tanhf(0.7978845608f * (sum + 0.044715f * sum * sum * sum)));
    
    // Apply Sigmoid
    float sigmoid = 1.0f / (1.0f + expf(-gelu));
    
    // Add bias
    output[out_idx] = sigmoid + bias[out_idx % out_channels];
}

torch::Tensor fused_conv_activations_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    // Get input dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    // Get weight dimensions
    int out_channels = weight.size(0);
    int kernel_depth = weight.size(1);
    int kernel_height = weight.size(2);
    int kernel_width = weight.size(3);
    
    // Calculate output dimensions
    int output_depth = (input_depth - kernel_depth) / 1 + 1;
    int output_height = (input_height - kernel_height) / 1 + 1;
    int output_width = (input_width - kernel_width) / 1 + 1;
    
    // Calculate total elements
    int total_elements = batch_size * out_channels * output_depth * output_height * output_width;
    
    // Create output tensor
    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());
    
    // Determine grid and block dimensions
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    // Launch kernel
    fused_conv_activations_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth,
        input_height,
        input_width,
        kernel_depth,
        kernel_height,
        kernel_width,
        1,
        1,
        1,
        output_depth,
        output_height,
        output_width,
        total_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_activations_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_activations_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_activations_bias_cuda(x, self.conv.weight, self.bias)