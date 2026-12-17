import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output, 
                                 int N, int C, int H, int W, int kernel_size, 
                                 int output_H, int output_W) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_H * output_W) return;

    int n = idx / (C * output_H * output_W);
    int remainder = idx % (C * output_H * output_W);
    int c = remainder / (output_H * output_W);
    remainder %= (output_H * output_W);
    int oh = remainder / output_W;
    int ow = remainder % output_W;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = oh * kernel_size + i;
            int input_w = ow * kernel_size + j;
            if (input_h < H && input_w < W) {
                sum += input[n * C * H * W + c * H * W + input_h * W + input_w];
            }
        }
    }
    sum /= (kernel_size * kernel_size);

    sum += bias[c];
    float log_sum = logf(sum);
    float total = log_sum;

    int output_idx = n * C * output_H * output_W + c * output_H * output_W + oh * output_W + ow;
    output[output_idx] = total * 10.0f;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    int output_H = H / kernel_size;
    int output_W = W / kernel_size;
    
    auto output = torch::empty({N, C, output_H, output_W}, input.options());
    
    int total_elements = N * C * output_H * output_W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W, kernel_size,
        output_H, output_W
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size);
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
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.bias, self.conv_transpose.kernel_size[0])