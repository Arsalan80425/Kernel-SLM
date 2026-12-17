import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused Conv2d kernel
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weights, float* output, 
                              int N, int C, int H, int W, int kernel_size, int stride, int padding,
                              int out_H, int out_W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_H * out_W) return;

    int n = idx / (out_H * out_W);
    int remainder = idx % (out_H * out_W);
    int h_out = remainder / out_W;
    int w_out = remainder % out_W;

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_h_start = h_out * stride - padding;
        int input_w_start = w_out * stride - padding;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= H) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= W) continue;
                int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
                int weight_idx = c * kernel_size * kernel_size + kh * kernel_size + kw;
                sum += input[input_idx] * weights[weight_idx];
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weights, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int kernel_size = weights.size(2);
    int out_H = (H + 2 * padding - kernel_size) / stride + 1;
    int out_W = (W + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, out_H, out_W}, input.options());
    int total_elements = N * out_H * out_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weights.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, kernel_size, stride, padding,
        out_H, out_W
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weights, int stride, int padding);
"""

# Load the CUDA extension
conv2d_ext = load_inline(
    name='conv2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)
    
    def forward(self, x):
        return conv2d_ext.conv2d_cuda(x, self.conv1.weight, self.conv1.stride[0], self.conv1.padding[0])