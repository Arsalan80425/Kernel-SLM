import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose + Scale + GlobalAvgPool2d
source = """
#include <torch/extension.h>

__global__ void fused_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float multiplier,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int C_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out) return;

    int n = idx / C_out;
    int c_out = idx % C_out;

    // ConvTranspose parameters
    int H_out_kernel = H_out;
    int W_out_kernel = W_out;

    // Output is [N, C_out, 1, 1], so each element is computed once
    output[idx] = 0.0f;

    // ConvTranspose computation
    for (int k = 0; k < C_in; ++k) {
        int start_h = (n * stride * H_out_kernel) - padding;
        int start_w = (n * stride * W_out_kernel) - padding;
        
        float sum = 0.0f;
        for (int h = 0; h < kernel_size; ++h) {
            int h_in = start_h + h;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int w = 0; w < kernel_size; ++w) {
                int w_in = start_w + w;
                if (w_in < 0 || w_in >= W_in) continue;
                
                int weight_idx = k * C_out * kernel_size * kernel_size + c_out * kernel_size * kernel_size;
                float w_val = weight[weight_idx + h * kernel_size + w];
                float input_val = input[((n * C_in + k) * H_in + h_in) * W_in + w_in];
                sum += w_val * input_val;
            }
        }
        sum += bias[k];
        sum *= multiplier;
        output[idx] += sum;
    }
}

torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float multiplier,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int output_channels
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    
    auto output = torch::empty({N, output_channels, 1, 1}, input.options());
    
    int total_elements = N * output_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        multiplier,
        output.data_ptr<float>(),
        N,
        C_in,
        H_in,
        W_in,
        kernel_size,
        stride,
        padding,
        output_padding,
        output_channels,
        H_out,
        W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float multiplier, 
                           int kernel_size, int stride, int padding, int output_padding, int output_channels);
"""

# Compile and load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.multiplier,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.out_channels
        )