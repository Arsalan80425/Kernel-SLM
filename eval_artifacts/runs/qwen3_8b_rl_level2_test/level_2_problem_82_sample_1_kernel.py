import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + Tanh + Scaling + Bias + MaxPool
source = """
#include <torch/extension.h>

__global__ void conv_tanh_scale_bias_max_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int kernel_size,
    int stride,
    int padding,
    int out_channels,
    int H_out,
    int W_out,
    int pool_kernel_size,
    float scaling_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_channels * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (out_channels * H_out * W_out);
    int remaining = idx % (out_channels * H_out * W_out);
    int c = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int i = remaining / W_out;
    int j = remaining % W_out;

    // Calculate input window for convolution
    int start_h = i * stride - padding;
    int start_w = j * stride - padding;
    
    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = start_h + kh;
            int input_w = start_w + kw;

            if (input_h >= 0 && input_h < H_in && input_w >= 0 && input_w < W_in) {
                int input_idx = n * C_in * H_in * W_in + 
                               c * H_in * W_in + 
                               input_h * W_in + 
                               input_w;
                
                float val = input[input_idx];
                val = tanhf(val);
                val *= scaling_factor;
                val += bias[c];
                
                sum_val += val;
                max_val = fmaxf(max_val, val);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor conv_tanh_scale_bias_max_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int pool_kernel_size
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 3, "Bias must be 3D (C_out, 1, 1)");
    
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int num_output_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;
    
    conv_tanh_scale_bias_max_pool_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_size, stride, padding,
        C_out, H_out, W_out,
        pool_kernel_size,
        weight.size(2)  // Using kernel_size from weight tensor
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_tanh_scale_bias_max_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int pool_kernel_size
);
"""

# Load the CUDA extension
conv_extension = load_inline(
    name='conv_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_tanh_scale_bias_max_pool_cuda'],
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
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        pool_kernel_size = self.max_pool.kernel_size
        
        return conv_extension.conv_tanh_scale_bias_max_pool_cuda(
            x,
            self.conv.weight,
            self.bias,
            kernel_size,
            stride,
            padding,
            pool_kernel_size
        )