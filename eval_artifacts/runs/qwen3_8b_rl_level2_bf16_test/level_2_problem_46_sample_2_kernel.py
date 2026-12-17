import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations and average pooling
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, float sub1, float sub2, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val -= sub1;
        val = tanhf(val);
        val -= sub2;
        output[idx] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float sub1, float sub2) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), sub1, sub2, num_elements);
    return output;
}

__global__ void avgpool2d_kernel(const float* input, float* output, int H_in, int W_in, int H_out, int W_out, int kernel_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = H_out * W_out;
    if (idx >= total_elements) return;

    int i = idx / W_out;
    int j = idx % W_out;

    int start_h = i * stride;
    int start_w = j * stride;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h = start_h + kh;
            int w = start_w + kw;
            if (h < H_in && w < W_in) {
                sum += input[h * W_in + w];
            }
        }
    }

    output[i * W_out + j] = sum / (kernel_size * kernel_size);
}

torch::Tensor avgpool2d_cuda(torch::Tensor input, int kernel_size, int stride) {
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in - kernel_size) / stride + 1;
    int W_out = (W_in - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), input.size(1), H_out, W_out}, input.options());
    int total_elements = H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    avgpool2d_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), H_in, W_in, H_out, W_out, kernel_size, stride);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float sub1, float sub2);
torch::Tensor avgpool2d_cuda(torch::Tensor input, int kernel_size, int stride);
"""

# Load the CUDA extension
fused_ops_ext = load_inline(
    name='fused_ops_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda', 'avgpool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops_ext.fused_ops_cuda(x, self.subtract1_value, self.subtract2_value)
        x = fused_ops_ext.avgpool2d_cuda(x, self.avgpool.kernel_size, self.avgpool.stride)
        return x