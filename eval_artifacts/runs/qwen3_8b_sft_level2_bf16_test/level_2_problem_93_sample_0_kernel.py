import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d + element-wise operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose_add_min_gelu_multiply_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    float add_value, float multiply_value, int padding_h, int padding_w,
    int stride_in, int stride_out, int stride_weight, int stride_bias) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices using ConvTranspose2d formula
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;
    
    float max_val = -INFINITY;
    for (int h_in = h_in_start; h_in < h_in_start + kernel_h; ++h_in) {
        for (int w_in = w_in_start; w_in < w_in_start + kernel_w; ++w_in) {
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in * stride_in + 
                               c_out * H_in * W_in * stride_out + 
                               h_in * W_in * stride_weight + 
                               w_in * stride_weight;
                float val = input[input_idx] * weight[input_idx + stride_weight];
                val += bias[input_idx + stride_bias];
                val += add_value;
                val = fminf(val, 0.0f);
                max_val = fmaxf(max_val, val);
            }
        }
    }

    // Compute GELU and apply multiplier
    float x = max_val;
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[idx] = gelu * multiply_value;
}

torch::Tensor conv_transpose_add_min_gelu_multiply_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    float add_value, float multiply_value, int padding_h, int padding_w) {

    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output dimensions
    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;
    int C_out = weight.size(0);

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Get stride information
    int stride_in = input.stride(0);
    int stride_out = output.stride(0);
    int stride_weight = weight.stride(0);
    int stride_bias = bias.stride(0);

    // Launch kernel
    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose_add_min_gelu_multiply_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w, stride_h, stride_w,
        add_value, multiply_value,
        padding_h, padding_w,
        stride_in, stride_out, stride_weight, stride_bias
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_add_min_gelu_multiply_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    float add_value, float multiply_value, int padding_h, int padding_w);
"""

# Load the CUDA extension
conv_extension = load_inline(
    name='conv_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_add_min_gelu_multiply_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        
        return conv_extension.conv_transpose_add_min_gelu_multiply_cuda(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias,
            kernel_h, kernel_w, 
            stride_h, stride_w,
            self.add_value, self.multiply_value,
            padding_h, padding_w
        )