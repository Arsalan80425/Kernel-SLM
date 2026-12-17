import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float scaling_factor, float* output, 
                                 int batch_size, int in_channels, int H_in, int W_in, int kernel_size, int stride, 
                                 int padding, int output_padding, int H_out, int W_out, int out_channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * H_out * W_out);
    int remainder = idx % (out_channels * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window positions
    int h_in_start = (h_out - output_padding) * stride - padding;
    int w_in_start = (w_out - output_padding) * stride - padding;
    
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            
            int input_idx = n * in_channels * H_in * W_in + 
                           c * H_in * W_in + 
                           h_in * W_in + 
                           w_in;
            sum += input[input_idx];
        }
    }

    // Apply operations
    float val = sum + bias[c];
    val = fminf(fmaxf(val, 0.0f), 1.0f);
    val *= scaling_factor;
    val = fminf(fmaxf(val, 0.0f), 1.0f);
    val /= scaling_factor;
    
    output[idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, 
                            int kernel_size, int stride, int padding, int output_padding) {
    auto sizes = input.sizes();
    int batch_size = sizes[0];
    int in_channels = sizes[1];
    int H_in = sizes[2];
    int W_in = sizes[3];
    
    // Calculate output dimensions
    int H_out = (H_in - 1) * stride - 2 * padding + output_padding + kernel_size;
    int W_out = (W_in - 1) * stride - 2 * padding + output_padding + kernel_size;
    
    auto output = torch::empty({batch_size, bias.size(0), H_out, W_out}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        H_in,
        W_in,
        kernel_size,
        stride,
        padding,
        output_padding,
        H_out,
        W_out,
        bias.size(0)
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, 
                            int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.scaling_factor,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )