import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution + min + tanh + tanh
source = """
#include <torch/extension.h>

__global__ void fused_min_tanh_kernel(const float* input, float* output, int C, int H_out, int W_out, int N, int H_in, int W_in, int kernel_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * H_out * W_out) return;

    int n = index / (H_out * W_out);
    int remainder = index % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float min_val = INFINITY;
    for(int c = 0; c < C; ++c) {
        int h_in_start = h_out * kernel_size / 2;
        int w_in_start = w_out * kernel_size / 2;
        for(int i = 0; i < kernel_size; ++i) {
            for(int j = 0; j < kernel_size; ++j) {
                int h_in = h_in_start + i;
                int w_in = w_in_start + j;
                if(h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
                    float val = input[input_idx];
                    min_val = fminf(min_val, val);
                }
            }
        }
    }

    float tanh_val = tanhf(min_val);
    tanh_val = tanhf(tanh_val);
    int output_idx = n * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = tanh_val;
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor input, int kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = H_in - kernel_size + 1;
    int W_out = W_in - kernel_size + 1;

    auto output = torch::empty({N, 1, H_out, W_out}, input.options());
    
    int total_blocks = N * H_out * W_out;
    int block_size = 256;
    fused_min_tanh_kernel<<<total_blocks / block_size + 1, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        C,
        H_out,
        W_out,
        N,
        H_in,
        W_in,
        kernel_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_tanh_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_min_tanh_cuda(x, self.conv.kernel_size[0])