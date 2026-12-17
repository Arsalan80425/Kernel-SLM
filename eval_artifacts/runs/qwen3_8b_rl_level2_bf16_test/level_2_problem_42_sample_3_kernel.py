import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output, 
                                 int B, int C, int H_prime, int W_prime, int H, int W,
                                 int kernel_size, int stride, int padding, int output_padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H_prime * W_prime) return;

    int b = idx / (C * H_prime * W_prime);
    int remainder = idx % (C * H_prime * W_prime);
    int c = remainder / (H_prime * W_prime);
    remainder %= (H_prime * W_prime);
    int hw = remainder;
    int h = hw / W_prime;
    int w = hw % W_prime;

    // Transpose Convolution
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h * stride - kh + padding - output_padding;
        if (h_in < 0 || h_in >= H) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w * stride - kw + padding - output_padding;
            if (w_in < 0 || w_in >= W) continue;
            int input_idx = b * C * H * W + c * H * W + h_in * W + w_in;
            sum += input[input_idx];
        }
    }
    float avg = sum / (kernel_size * kernel_size);
    
    // Add bias
    avg += bias[c];
    
    // Log-sum-exp
    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size * kernel_size; ++i) {
        float val = avg + bias[c];
        max_val = fmaxf(max_val, val);
    }
    float sum_exp = 0.0f;
    for (int i = 0; i < kernel_size * kernel_size; ++i) {
        sum_exp += expf(avg + bias[c] - max_val);
    }
    float log_sum_exp = max_val + logf(sum_exp);
    
    // Sum
    float total = log_sum_exp;
    for (int i = 0; i < kernel_size * kernel_size; ++i) {
        total += log_sum_exp;
    }
    
    // Multiply by 10
    output[idx] = total * 10.0f;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, 
                             int stride, int padding, int output_padding) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int H_prime = (H - padding + output_padding * 2) / stride + 1;
    int W_prime = (W - padding + output_padding * 2) / stride + 1;
    
    auto output = torch::empty({B, C, H_prime, W_prime}, input.options());
    
    int num_elements = B * C * H_prime * W_prime;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H_prime, W_prime, H, W,
        kernel_size, stride, padding, output_padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, 
                             int stride, int padding, int output_padding);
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
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, 
            self.bias, 
            self.conv_transpose.kernel_size[0], 
            self.conv_transpose.stride[0], 
            self.conv_transpose.padding[0], 
            self.conv_transpose.output_padding[0]
        )