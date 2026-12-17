import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + AvgPool2d + Sigmoid + Sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_avgpool_sigmoid_sum_kernel(
    const float* input, float* output,
    int B, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = B * C_out * H_out * W_out;
    if (idx >= total_output_elements) return;

    // Decompose index into n, c_out, i, j
    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    float sum_val = 0.0f;

    // Compute convolution sum
    for (int di = 0; di < kernel_size; ++di) {
        for (int dj = 0; dj < kernel_size; ++dj) {
            int ni = n;
            int ci = c_out;
            int hi = i + di;
            int wi = j + dj;

            // Check if input position is valid
            if (hi >= H_in || wi >= W_in || hi < 0 || wi < 0) continue;

            // Calculate input index
            int input_idx = ni * C_in * H_in * W_in +
                           ci * H_in * W_in +
                           hi * W_in +
                           wi;
            sum_val += input[input_idx];
        }
    }

    // Apply average pooling and sigmoid
    float avg = sum_val / (kernel_size * kernel_size);
    float sigmoid_val = 1.0f / (1.0f + expf(-avg));

    // Accumulate sum for output
    output[idx] = sigmoid_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = C_in;
    int H_out = (H_in + 2*padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2*padding - kernel_size) / stride + 1;

    auto output = torch::empty({B, C_out}, input.options());
    
    int total_elements = B * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_avgpool_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        return fused_ops.fused_ops_cuda(x, kernel_size, stride, padding)