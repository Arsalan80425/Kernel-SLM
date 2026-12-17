import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused convolution, subtraction, and Mish activation
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>

__global__ void conv_sub_mish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int H, int W,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int pad_h, int pad_w, float subtract1, float subtract2,
    int C_out, int kernel_h_out, int kernel_w_out, int H_out, int W_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output dimensions
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window
    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;
    float sum = 0.0f;

    // Perform convolution
    for (int kh = 0; kh < kernel_h_out; ++kh) {
        for (int kw = 0; kw < kernel_w_out; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                int c_in = c_out * C / C_out;
                sum += input[n * C * H * W + c_in * H * W + h_in * W + w_in] * weight[c_in * C_out + c_out];
            }
        }
    }

    // Apply bias and subtraction
    float val = (sum + bias[c_out]) - subtract1 - subtract2;

    // Compute Mish activation
    float x = val;
    float softplus = logf(1.0f + expf(x));
    output[idx] = x * tanhf(softplus);
}

torch::Tensor conv_sub_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                 int kernel_h, int kernel_w, int stride_h, int stride_w,
                                 int pad_h, int pad_w) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int C_out = weight.size(0);
    int kernel_h_out = weight.size(2);
    int kernel_w_out = weight.size(3);
    int H_out = (H + 2 * pad_h - kernel_h_out) / stride_h + 1;
    int W_out = (W + 2 * pad_w - kernel_w_out) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    int total = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    conv_sub_mish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w, stride_h, stride_w,
        pad_h, pad_w,
        bias[0].item<float>(), bias[1].item<float>(),
        C_out, kernel_h_out, kernel_w_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_sub_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                 int kernel_h, int kernel_w, int stride_h, int stride_w,
                                 int pad_h, int pad_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_sub_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        pad_h = self.conv.padding[0]
        pad_w = self.conv.padding[1]
        return fused_ops.conv_sub_mish_cuda(x, self.conv.weight, self.conv.bias, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w)