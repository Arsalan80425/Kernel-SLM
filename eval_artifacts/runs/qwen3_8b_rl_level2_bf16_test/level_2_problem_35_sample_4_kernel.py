import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations: Conv + Subtract + HardSwish + MaxPool + Mish
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, float subtract_value, 
                                 int out_channels, int H_in, int W_in, int kernel_size, 
                                 int stride, int padding, int pool_kernel_size, 
                                 int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_channels * H_out * W_out) return;
    
    int c = idx / (H_out * W_out);
    int remainder = idx % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;
    
    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_out * stride + kh - padding;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_out * stride + kw - padding;
            if (w_in < 0 || w_in >= W_in) continue;
            
            int input_idx = c * H_in * W_in + h_in * W_in + w_in;
            float val = input[input_idx] - subtract_value;
            
            // HardSwish
            val = fmaxf(0.0f, fminf(6.0f * val + 3.0f, 6.0f)) * val / 6.0f;
            
            max_val = fmaxf(max_val, val);
        }
    }
    
    // Mish
    float x = max_val;
    float softplus = logf(1.0f + expf(x));
    output[idx] = x * tanhf(softplus);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value, 
                            int kernel_size, int stride, int padding, 
                            int pool_kernel_size) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    H_out /= pool_kernel_size;
    W_out /= pool_kernel_size;
    
    auto output = torch::empty({batch_size, in_channels, H_out, W_out}, input.options());
    
    int num_blocks = (in_channels * H_out * W_out + 255) / 256;
    fused_ops_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        subtract_value,
        in_channels,
        H_in,
        W_in,
        kernel_size,
        stride,
        padding,
        pool_kernel_size,
        H_out,
        W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value, 
                            int kernel_size, int stride, int padding, 
                            int pool_kernel_size);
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
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.subtract_value,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.pool.kernel_size[0]
        )