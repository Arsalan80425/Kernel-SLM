import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv + tanh + scale + bias + max_pool
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_h,
    int output_w,
    int pool_kernel_h,
    int pool_kernel_w,
    int pool_stride_h,
    int pool_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (idx >= total_elements) return;

    // Calculate 4D output indices
    int b = idx / (out_channels * output_h * output_w);
    int rem = idx % (out_channels * output_h * output_w);
    int c = rem / (output_h * output_w);
    rem = rem % (output_h * output_w);
    int i = rem / output_w;
    int j = rem % output_w;

    // Compute conv output coordinates
    int input_i_start = i * stride_h;
    int input_j_start = j * stride_w;
    float sum = 0.0f;

    for (int di = 0; di < kernel_h; ++di) {
        for (int dj = 0; dj < kernel_w; ++dj) {
            int input_i = input_i_start + di;
            int input_j = input_j_start + dj;
            
            if (input_i >= 0 && input_i < input_h && 
                input_j >= 0 && input_j < input_w) {
                
                int input_idx = (b * in_channels + c) * input_h * input_w + 
                               input_i * input_w + input_j;
                sum += weight[di * kernel_w + dj] * input[input_idx];
            }
        }
    }

    // Apply activation, scaling, bias
    float conv_out = tanhf(sum) * scaling_factor + bias[c];

    // Apply max pooling
    float max_val = -INFINITY;
    for (int pi = 0; pi < pool_kernel_h; ++pi) {
        for (int pj = 0; pj < pool_kernel_w; ++pj) {
            int pool_i = i * pool_stride_h + pi;
            int pool_j = j * pool_stride_w + pj;
            
            if (pool_i < output_h && pool_j < output_w) {
                int output_idx = (b * out_channels + c) * output_h * output_w + 
                               pool_i * output_w + pool_j;
                max_val = fmaxf(max_val, output[output_idx]);
            }
        }
    }

    int output_idx = (b * out_channels + c) * output_h * output_w + i * output_w + j;
    output[output_idx] = max_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pool_kernel_h,
    int pool_kernel_w,
    int pool_stride_h,
    int pool_stride_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    int out_channels = weight.size(0);
    int kernel_area = kernel_h * kernel_w;
    
    // Calculate output dimensions
    int output_h = (input_h - kernel_h) / stride_h + 1;
    int output_w = (input_w - kernel_w) / stride_w + 1;
    
    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());
    
    int num_elements = batch_size * out_channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        output_h,
        output_w,
        pool_kernel_h,
        pool_kernel_w,
        pool_stride_h,
        pool_stride_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pool_kernel_h,
    int pool_kernel_w,
    int pool_stride_h,
    int pool_stride_w
);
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
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        pool_kernel_h, pool_kernel_w = self.max_pool.kernel_size
        pool_stride_h, pool_stride_w = self.max_pool.stride
        
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.scaling_factor,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pool_kernel_h,
            pool_kernel_w,
            pool_stride_h,
            pool_stride_w
        )