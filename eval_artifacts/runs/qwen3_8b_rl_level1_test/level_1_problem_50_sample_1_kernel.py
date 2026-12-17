import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused Conv2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, const float* bias, float* output,
                              int N, int C, int H, int W, int kernel_h, int kernel_w, int stride_h, int stride_w,
                              int pad_h, int pad_w, int out_h, int out_w, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_h * out_w) return;

    // Calculate output indices
    int n = idx / (out_h * out_w);
    int remaining = idx % (out_h * out_w);
    int oh = remaining / out_w;
    int ow = remaining % out_w;

    // Calculate input window start positions
    int ih_start = oh * stride_h - pad_h;
    int iw_start = ow * stride_w - pad_w;

    float sum = 0.0f;

    // Apply weight and bias
    for (int c = 0; c < channels; ++c) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int ih = ih_start + kh;
                int iw = iw_start + kw;
                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                    int input_idx = n * C * H * W + c * H * W + ih * W + iw;
                    int weight_idx = c * kernel_h * kernel_w + kh * kernel_w + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    output[idx] = sum + bias[0];  // Assuming single bias value
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_h, int kernel_w, int stride_h, int stride_w,
                          int pad_h, int pad_w) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int out_h = (H + 2 * pad_h - kernel_h) / stride_h + 1;
    int out_w = (W + 2 * pad_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, out_h, out_w}, input.options());

    int total_elements = N * out_h * out_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        out_h, out_w,
        C
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_h, int kernel_w, int stride_h, int stride_w,
                          int pad_h, int pad_w);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)
    
    def forward(self, x):
        return conv2d_extension.conv2d_cuda(
            x,
            self.conv1.weight,
            self.conv1.bias,
            self.conv1.kernel_size[0],
            self.conv1.kernel_size[1],
            self.conv1.stride[0],
            self.conv1.stride[1],
            self.conv1.padding[0],
            self.conv1.padding[1]
        )