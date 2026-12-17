import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_tanh_scale_bias_maxpool_kernel(
    const float* input,
    const float* conv_weight,
    const float* conv_bias,
    const float* bias,
    float scaling_factor,
    const int* input_shape,
    const int* conv_weight_shape,
    const int* conv_bias_shape,
    const int* bias_shape,
    const int* conv_params,
    const int* pool_params,
    float* output
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_size) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;
    float sum = 0.0f;

    // Perform convolution
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            if (h_in >= 0 && h_in < input_h && w_in >= 0 && w_in < input_w) {
                int input_idx = n * C_in * input_h * input_w + c_in * input_h * input_w + h_in * input_w + w_in;
                sum += conv_weight[c_out * C_in * kernel_h * kernel_w + c_in * kernel_h * kernel_w + kh * kernel_w + kw] * input[input_idx];
            }
        }
    }

    // Apply activation, scaling, bias, and pooling
    float val = tanhf(sum + conv_bias[c_out]) * scaling_factor + bias[c_out];
    int pool_h_start = h_out * pool_stride_h - pool_padding_h;
    int pool_w_start = w_out * pool_stride_w - pool_padding_w;
    float max_val = -INFINITY;
    for (int ph = 0; ph < pool_kernel_h; ++ph) {
        for (int pw = 0; pw < pool_kernel_w; ++pw) {
            int h_pool = pool_h_start + ph;
            int w_pool = pool_w_start + pw;
            if (h_pool >= 0 && h_pool < H_out && w_pool >= 0 && w_pool < W_out) {
                int out_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h_pool * W_out + w_pool;
                max_val = fmaxf(max_val, val);
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor fused_conv_tanh_scale_bias_maxpool_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int pool_kernel_size,
    int pool_stride
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    // Get output dimensions
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    int C_out = conv_weight.size(0);
    
    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    // Launch kernel
    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_tanh_scale_bias_maxpool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        conv_weight.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bias.data_ptr<float>(),
        static_cast<float>(kernel_size),
        input_shape.data_ptr<int64_t>(),
        conv_weight_shape.data_ptr<int64_t>(),
        conv_bias_shape.data_ptr<int64_t>(),
        bias_shape.data_ptr<int64_t>(),
        conv_params.data_ptr<int64_t>(),
        pool_params.data_ptr<int64_t>(),
        output.data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_tanh_scale_bias_maxpool_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int pool_kernel_size,
    int pool_stride
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_tanh_scale_bias_maxpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_tanh_scale_bias_maxpool_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.max_pool.kernel_size[0],
            self.max_pool.stride[0]
        )