import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + InstanceNorm + Divide
source = """
#include <torch/extension.h>

__global__ void fused_conv_instnorm_divide_kernel(
    const float* input, float* output,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size, float divide_by
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    // Decompose index
    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder = remainder % (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    // Compute sum for convolution
    float sum = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            int ni = i + di;
            int nj = j + dj;
            if (ni >= 0 && ni < H_in && nj >= 0 && nj < W_in) {
                sum += input[((n * C + c) * H_in + ni) * W_in + nj];
            }
        }
    }

    // Compute mean and variance for channel
    float mean = sum / (kernel_size * kernel_size);
    float variance = sum * sum / (kernel_size * kernel_size) - mean * mean;

    // Normalize and divide
    float normalized = (sum - mean) / sqrtf(variance + 1e-5f);
    output[idx] = normalized / divide_by;
}

torch::Tensor fused_conv_instnorm_divide_cuda(
    torch::Tensor input, int kernel_size, float divide_by
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = H_in;
    int W_out = W_in;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_instnorm_divide_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, divide_by
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_instnorm_divide_cuda(torch::Tensor input, int kernel_size, float divide_by);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_instnorm_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.fused_conv_instnorm_divide_cuda(
            x, self.conv.kernel_size[0], self.divide_by
        )