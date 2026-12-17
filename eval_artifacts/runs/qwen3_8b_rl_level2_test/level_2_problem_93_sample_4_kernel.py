import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose_add_min_gelu_mul_kernel(
    const float* input, float* output,
    int N, int C, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    float add_val, float mul_val,
    int num_output_elements
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output_elements) return;

    // Calculate spatial indices
    int h_out = idx / W_out;
    int w_out = idx % W_out;
    
    // Calculate input indices for each spatial position
    int h_in_start = (h_out - kernel_h) / stride_h;
    int w_in_start = (w_out - kernel_w) / stride_w;
    
    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                float val = input[(idx / W_out) * C * H_in * W_in + h_in * W_in + w_in];
                max_val = fmaxf(max_val, val);
            }
        }
    }
    
    float val = max_val + add_val;
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    output[idx] = gelu * mul_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, float add_val, float mul_val) {
    auto sizes = input.sizes();
    int N = sizes[0];
    int C = sizes[1];
    int H_in = sizes[2];
    int W_in = sizes[3];
    
    // Calculate output dimensions
    int H_out = (H_in - 1) * stride_h + kernel_h;
    int W_out = (W_in - 1) * stride_w + kernel_w;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int num_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    conv_transpose_add_min_gelu_mul_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        C, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        add_val, mul_val,
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, float add_val, float mul_val);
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
        return fused_ops.fused_ops_cuda(x, kernel_h, kernel_w, stride_h, stride_w, self.add_value, self.multiply_value)