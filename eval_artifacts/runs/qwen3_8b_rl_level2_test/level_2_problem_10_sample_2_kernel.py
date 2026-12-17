import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused kernels for each operation
source = """
#include <torch/extension.h>

// Fused ConvTranspose2d, MaxPool2d, Hardtanh, Mean, Tanh
__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, W_in,
    int C_out, H_out, W_out,
    int kernel_h, kernel_w,
    int stride_h, stride_w,
    int padding_h, padding_w,
    int maxpool_kernel_h, maxpool_kernel_w,
    int maxpool_stride_h, maxpool_stride_w,
    float hardtanh_min, hardtanh_max,
    int H_out_pool, W_out_pool
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out_pool * W_out_pool) return;

    // Calculate output indices
    int n = idx / (C_out * H_out_pool * W_out_pool);
    int c_out = (idx / (H_out_pool * W_out_pool)) % C_out;
    int h_pool = (idx / W_out_pool) % H_out_pool;
    int w_pool = idx % W_out_pool;

    // Calculate input window for ConvTranspose
    int h_in_start = h_pool * maxpool_stride_h - padding_h;
    int w_in_start = w_pool * maxpool_stride_w - padding_w;

    float max_val = -INFINITY;
    for (int h_in = h_in_start; h_in < h_in_start + maxpool_kernel_h; ++h_in) {
        for (int w_in = w_in_start; w_in < w_in_start + maxpool_kernel_w; ++w_in) {
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    // Apply Hardtanh and compute mean
    float val = fmaxf(fminf(max_val, hardtanh_max), hardtanh_min);
    float sum = 0.0f;
    for (int i = 0; i < maxpool_kernel_h * maxpool_kernel_w; ++i) {
        sum += val;
    }
    float mean_val = sum / (maxpool_kernel_h * maxpool_kernel_w);
    output[idx] = tanhf(mean_val);
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int maxpool_kernel_h, int maxpool_kernel_w,
    int maxpool_stride_h, int maxpool_stride_w,
    float hardtanh_min, float hardtanh_max
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Compute ConvTranspose output dimensions
    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    // Compute MaxPool output dimensions
    int H_out_pool = (H_out + 2 * padding_h - maxpool_kernel_h) / maxpool_stride_h + 1;
    int W_out_pool = (W_out + 2 * padding_w - maxpool_kernel_w) / maxpool_stride_w + 1;

    // Create output tensor
    auto output = torch::empty({N, weight.size(0), H_out_pool, W_out_pool}, input.options());

    // Launch kernel
    int total_elements = N * weight.size(0) * H_out_pool * W_out_pool;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        weight.size(0), H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        maxpool_kernel_h, maxpool_kernel_w,
        maxpool_stride_h, maxpool_stride_w,
        hardtanh_min, hardtanh_max,
        H_out_pool, W_out_pool
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int maxpool_kernel_h, int maxpool_kernel_w,
    int maxpool_stride_h, int maxpool_stride_w,
    float hardtanh_min, float hardtanh_max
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.maxpool.kernel_size[0],
            self.maxpool.kernel_size[1],
            self.maxpool.stride[0],
            self.maxpool.stride[1],
            self.hardtanh.min_val,
            self.hardtanh.max_val
        )