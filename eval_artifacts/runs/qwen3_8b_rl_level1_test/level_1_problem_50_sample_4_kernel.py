import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + Pooling + Activation
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_pool_kernel(const float* input, const float* weight, const float* bias, float* output,
                                                 int N, int C_in, int H_in, W_in, int kernel_h, int kernel_w,
                                                 int stride_h, int stride_w, int padding_h, int padding_w,
                                                 int output_h, int output_w, float eps) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_in * output_h * output_w) return;

    // Decompose index
    int n = idx / (C_in * output_h * output_w);
    int c_in = (idx / (output_h * output_w)) % C_in;
    int h_out = (idx / output_w) % output_h;
    int w_out = idx % output_w;

    // Calculate window start positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Compute window sum
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;

            // Calculate input index
            int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx];
        }
    }

    // Apply pooling and activation
    float pool_val = sum / (kernel_h * kernel_w);
    output[idx] = pool_val > 0.0f ? sqrtf(pool_val) : 0.0f;
}

torch::Tensor fused_conv_transpose_pool_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                            int kernel_h, int kernel_w, int stride_h, int stride_w,
                                            int padding_h, int padding_w, float eps) {

    // Get input dimensions
    auto input_sizes = input.sizes();
    int N = input_sizes[0];
    int C_in = input_sizes[1];
    int H_in = input_sizes[2];
    int W_in = input_sizes[3];

    // Calculate output dimensions
    int output_h = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_in, output_h, output_w}, input.options());

    // Launch kernel
    int total_elements = N * C_in * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_h, output_w,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_pool_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                            int kernel_h, int kernel_w, int stride_h, int stride_w,
                                            int padding_h, int padding_w, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)

    def forward(self, x):
        return fused_ops.fused_conv_transpose_pool_cuda(
            x, self.conv1.weight, self.conv1.bias,
            self.conv1.kernel_size[0], self.conv1.kernel_size[1],
            self.conv1.stride[0], self.conv1.stride[1],
            self.conv1.padding[0], self.conv1.padding[1],
            1e-8  # epsilon for numerical stability
        )