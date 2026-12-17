import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused conv + activation CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_activation_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int stride_h,
    int stride_w,
    int weight_h,
    int weight_w,
    int total_threads
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_threads) return;

    // Calculate 4D output indices
    int n = idx / (out_channels * output_h * output_w);
    int remainder = idx % (out_channels * output_h * output_w);
    int c_out = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int h_out = remainder / output_w;
    int w_out = remainder % output_w;

    // Calculate input window
    int h_in_start = h_out * stride_h - (kernel_h / 2);
    int w_in_start = w_out * stride_w - (kernel_w / 2);

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= input_h) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= input_w) continue;
            
            int c_in = c_out;
            int weight_idx = c_out * in_channels * kernel_h * kernel_w + 
                            kh * kernel_w + kw;
            
            sum += input[n * in_channels * input_h * input_w + 
                        c_in * input_h * input_w + 
                        h_in * input_w + 
                        w_in] * 
                   weight[weight_idx];
        }
    }

    sum += bias[c_out];
    
    // HardSwish + ReLU
    float x = sum;
    x = fmaxf(0.0f, x + 3.0f) * fminf(1.0f, (x + 3.0f) / 6.0f);
    x = fmaxf(0.0f, x);
    output[n * out_channels * output_h * output_w + 
           c_out * output_h * output_w + 
           h_out * output_w + w_out] = x;
}

torch::Tensor fused_conv_activation_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    // Get input dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    // Calculate output dimensions
    int output_h = (input_h + 2*padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2*padding_w - kernel_w) / stride_w + 1;
    int out_channels = weight.size(0);
    
    // Create output tensor
    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, 
                              input.options());
    
    // Determine kernel launch parameters
    int total_threads = batch_size * out_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;
    
    // Launch kernel
    fused_conv_activation_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        input_h,
        input_w,
        output_h,
        output_w,
        stride_h,
        stride_w,
        kernel_h,
        kernel_w,
        total_threads
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_activation_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        
    def forward(self, x):
        # Get kernel parameters from conv layer
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        padding_h = self.conv.padding[0]
        padding_w = self.conv.padding[1]
        
        # Execute fused kernel
        return fused_ops.fused_conv_activation_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w
        )