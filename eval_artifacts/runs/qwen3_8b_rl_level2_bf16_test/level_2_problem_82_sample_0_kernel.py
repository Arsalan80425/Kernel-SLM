import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_tanh_scale_add_kernel(const float* input, const float* bias, float scaling_factor, float* output, int N, int C, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    int n = idx / (C * H_out * W_out);
    int c = (idx / (H_out * W_out)) % C;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int input_offset = n * C * H_out * W_out * kernel_size * kernel_size + c * H_out * W_out * kernel_size * kernel_size;
    float val = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_out * pool_stride + kh;
            int w_in = w_out * pool_stride + kw;
            if (h_in >= H && w_in >= W) continue;
            val += input[input_offset + h_in * W * kernel_size * kernel_size + w_in * kernel_size * kernel_size + kh * kernel_size + kw];
        }
    }
    val /= kernel_size * kernel_size;
    val = tanhf(val) * scaling_factor + bias[c];
    output[idx] = val;
}

torch::Tensor fused_tanh_scale_add_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, int kernel_size, int pool_stride, int pool_kernel_size) {
    auto input_contig = input.contiguous();
    int N = input_contig.size(0);
    int C = input_contig.size(1);
    int H = input_contig.size(2);
    int W = input_contig.size(3);
    int H_out = (H - pool_kernel_size) / pool_stride + 1;
    int W_out = (W - pool_kernel_size) / pool_stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_tanh_scale_add_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        N, C, H_out, W_out
    );

    return output;
}

torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding) {
    auto input_contig = input.contiguous();
    int N = input_contig.size(0);
    int C = input_contig.size(1);
    int H = input_contig.size(2);
    int W = input_contig.size(3);
    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        H_out, W_out,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_tanh_scale_add_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, int kernel_size, int pool_stride, int pool_kernel_size);
torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_tanh_scale_add_cuda', 'conv_cuda'],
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
        x = fused_ops.conv_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0])
        x = fused_ops.fused_tanh_scale_add_cuda(x, self.bias, self.scaling_factor, self.conv.kernel_size[0], self.max_pool.stride, self.max_pool.kernel_size)
        return x