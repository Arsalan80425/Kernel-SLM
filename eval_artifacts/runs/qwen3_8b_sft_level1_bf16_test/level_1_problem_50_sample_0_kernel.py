import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused conv and activation CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_kernel(
    const float* input, const float* weight, float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int pad_h, int pad_w,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int h_in = h_start + kh;
                int w_in = w_start + kw;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C_in * H_in * W_in +
                                   c_in * H_in * W_in +
                                   h_in * W_in +
                                   w_in;
                    int weight_idx = c_out * C_in * kernel_h * kernel_w +
                                     kh * kernel_w +
                                     kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }
    output[idx] = fmaxf(sum, 0.0f);
}

torch::Tensor fused_conv_relu_cuda(
    torch::Tensor input, torch::Tensor weight,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * pad_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, kernel_h, kernel_w,
        stride_h, stride_w, pad_h, pad_w,
        H_out, W_out
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_cuda(torch::Tensor input, torch::Tensor weight,
                                   int kernel_h, int kernel_w,
                                   int stride_h, int stride_w,
                                   int pad_h, int pad_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2)

    def forward(self, x):
        return fused_ops.fused_conv_relu_cuda(
            x,
            self.conv1.weight,
            11,
            11,
            4,
            4,
            2,
            2
        )