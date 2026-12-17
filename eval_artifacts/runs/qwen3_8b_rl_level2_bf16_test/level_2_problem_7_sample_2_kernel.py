import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused 3D convolution + activations + bias
source = """
#include <torch/extension.h>

__global__ void conv_act_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int input_d, int input_h, int input_w,
    int output_d, int output_h, int output_w,
    int stride_d, int stride_h, int stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    if (idx >= total_elements) return;

    // Compute 5D output indices
    int n = idx / (out_channels * output_d * output_h * output_w);
    int rem = idx % (out_channels * output_d * output_h * output_w);
    int c_out = rem / (output_d * output_h * output_w);
    rem = rem % (output_d * output_h * output_w);
    int d_out = rem / (output_h * output_w);
    rem = rem % (output_h * output_w);
    int h_out = rem / output_w;
    int w_out = rem % output_w;

    // Calculate input window start indices
    int d_start = d_out * stride_d;
    int h_start = h_out * stride_h;
    int w_start = w_out * stride_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;
                
                // Check if input window is valid
                if (d_in >= input_d || h_in >= input_h || w_in >= input_w) continue;
                
                // Calculate input channel index for current weight
                int c_in = (c_out * in_channels) / out_channels;
                int weight_idx = c_out * in_channels * kernel_d * kernel_h * kernel_w 
                               + c_in * kernel_d * kernel_h * kernel_w 
                               + kd * kernel_h * kernel_w 
                               + kh * kernel_w 
                               + kw;
                
                // Calculate input element index
                int input_idx = n * in_channels * input_d * input_h * input_w
                              + c_in * input_d * input_h * input_w
                              + d_in * input_h * input_w
                              + h_in * input_w
                              + w_in;
                
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    // Apply activation functions and add bias
    float val = sum + bias[c_out];
    val = fmaxf(0.0f, val);                  // ReLU
    val = fmaxf(0.01f * val, val);           // LeakyReLU
    val = 0.5f * (val + tanhf(val * 0.5f));  // GELU
    val = 1.0f / (1.0f + expf(-val));        // Sigmoid
    val += bias[c_out];                      // Add self.bias
    
    output[idx] = val;
}

torch::Tensor conv_act_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t kernel_d,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_d,
    int64_t stride_h,
    int64_t stride_w
) {
    // Get input dimensions
    auto input_sizes = input.sizes();
    int batch_size = input_sizes[0];
    int in_channels = input_sizes[1];
    int input_d = input_sizes[2];
    int input_h = input_sizes[3];
    int input_w = input_sizes[4];
    
    // Calculate output dimensions
    int output_d = input_d - kernel_d + 1;
    int output_h = input_h - kernel_h + 1;
    int output_w = input_w - kernel_w + 1;
    int out_channels = weight.size(0);
    
    // Create output tensor
    auto output = torch::empty({batch_size, out_channels, output_d, output_h, output_w}, input.options());
    
    // Launch kernel
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_act_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        input_d, input_h, input_w,
        output_d, output_h, output_w,
        stride_d, stride_h, stride_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_act_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t kernel_d,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_d,
    int64_t stride_h,
    int64_t stride_w
);
"""

# Load CUDA extension
conv_act_bias = load_inline(
    name='conv_act_bias',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_act_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_act_bias.conv_act_bias_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.kernel_size[2],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.stride[2]
        )